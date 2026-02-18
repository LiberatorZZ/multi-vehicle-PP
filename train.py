# train.py
"""
Launch script: Ray Tune + RLlib PPO (MAPPO with centralised critic).

Occupancy-map plug-in
---------------------
Three ways to give the planner your map (pick one):

  A) PGM file  --  set these keys in env_config:
        "occupancy_map_path"  : "/path/to/map.pgm"
        "occ_map_resolution"  : 0.5          # metres per cell
        "occ_map_origin"      : [0.0, 0.0]   # world (x,y) of bottom-left corner

  B) Programmatic  --  after env creation, before training:
        from hybrid_astar import NumpyOccupancyMap
        env = env_creator(env_config)
        env.set_occupancy_map(NumpyOccupancyMap(grid, origin, resolution))

  C) Nothing  --  leave "occupancy_map_path" as None.
        REPLAN will still run; it uses a straight-line fallback that inflates
        around dynamic obstacles (other vehicles + static obstacles).
"""

import os
import math

import ray
from ray import tune
from ray.tune.registry import register_env
from ray.rllib.algorithms.ppo import PPOConfig

from MARL_env import MultiVehiclePathPlanningEnv
from mappo_model import register_cc_model


# ---------------------------------------------------------------------------
# Dummy path generator  --  replace with your Hybrid A* output
#     paths[i] = [(x, y, yaw_rad), ...]
# ---------------------------------------------------------------------------
def make_dummy_paths(num_vehicles: int):
    """
    Straight-line paths along +X, staggered in Y so vehicles don't overlap.
    yaw = 0 rad  (facing +X).
    """
    paths = []
    for i in range(num_vehicles):
        path = []
        x0   = 10.0
        y0   = 10.0 + i * 6.0        # 6 m gap > collision_dist (4 m)
        yaw  = 0.0                    # radians
        for k in range(120):
            path.append((x0 + 0.8 * k, y0, yaw))
        paths.append(path)
    return paths


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import torch
    ray.init(ignore_reinit_error=True)
    register_cc_model()

    ENV_NAME = "isaac_multi_vehicle_ctde"

    def env_creator(env_config):
        return MultiVehiclePathPlanningEnv(env_config)

    register_env(ENV_NAME, env_creator)

    # ---------- hyper-params ----------
    num_vehicles = 3
    paths        = make_dummy_paths(num_vehicles)

    env_config = {
        "num_vehicles":       num_vehicles,
        "num_obstacles":      3,
        "map_usd":            "/home/isuzu/Desktop/MapA.usd",
        "vehicle_usd":        "/home/isuzu/Desktop/Truck1.usd",
        "obstacle_usd":       "/home/isuzu/Desktop/Truck1.usd",
        "paths":              paths,
        "dt":                 0.02,
        "sub_steps":          5,
        "collision_dist":     4.0,
        "waypoint_reach_dist": 1.5,
        "max_steps":          400,
        "headless":           True,       # set False for visual debugging

        # ---------- replan ----------
        "replan_cooldown":    5,          # min env-steps between two replans (same agent)

        # ---------- occupancy map (Option A) ----------
        # Set to your PGM path to enable full grid-based replanning.
        # Leave as None to use the straight-line + dynamic-inflation fallback.
        "occupancy_map_path": None,       # e.g. "/home/isuzu/Desktop/map.pgm"
        "occ_map_resolution": 1.0,        # metres per cell
        "occ_map_origin":     [0.0, 0.0], # world (x,y) of bottom-left corner

        # ---------- reward weights ----------
        "w_progress":  1.0,
        "w_collision": -20.0,
        "w_stop":      -0.05,
        "w_replan":    -0.3,
        "w_goal":      10.0,
        "w_time":      -0.01,
    }

    # ---------- shared model config ----------
    MODEL_CFG = {
        "custom_model":  "cc_mappo_torch",
        "fcnet_hiddens": [256, 256],
    }

    # ---------- policy definition ----------
    policies = {
        "shared_policy": (None, None, None, {"model": MODEL_CFG})
    }

    def policy_mapping_fn(agent_id, *args, **kwargs):
        return "shared_policy"

    # ---------- GPU auto-detect ----------
    num_gpus = 1 if torch.cuda.is_available() else 0

    # ---------- RLlib config ----------
    config = (
        PPOConfig()
        .environment(env=ENV_NAME, env_config=env_config)
        .rollouts(num_rollout_workers=0, rollout_fragment_length=200)
        .training(
            gamma=0.99,
            lambda_=0.95,
            lr=3e-4,
            train_batch_size=4000,
            sgd_minibatch_size=512,
            num_sgd_iter=10,
            clip_param=0.2,
            vf_clip_param=10.0,
            entropy_coeff=0.01,
            model=MODEL_CFG,
        )
        .resources(num_gpus=num_gpus)
        .framework("torch")
        .multi_agent(
            policies=policies,
            policy_mapping_fn=policy_mapping_fn,
            policies_to_train=["shared_policy"],
        )
    )

    # ---------- run ----------
    tune.Tuner(
        "PPO",
        param_space=config.to_dict(),
        run_config=tune.RunConfig(
            stop={"training_iteration": 200},
            local_dir=os.path.expanduser("~/ray_results_isaac_mappo"),
            name="isaac_ctde_mappo",
        ),
    ).fit()

    ray.shutdown()
