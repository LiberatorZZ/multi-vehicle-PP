# train_no_tune.py
import os
import time
import ray
from ray.tune.registry import register_env
from ray.rllib.algorithms.ppo import PPOConfig

from MARL_env_revised_v2 import MultiVehiclePathPlanningEnv
from mappo_model import register_cc_model


# def make_dummy_paths(num_vehicles: int):
#     # same as your train.py idea: staggered so initial collision is unlikely
#     paths = []
#     for i in range(num_vehicles):
#         path = []
#         x0 = 10.0
#         y0 = 10.0 + i * 6.0
#         yaw = 0.0
#         for k in range(120):
#             path.append((x0 + 0.8 * k, y0, yaw))
#         paths.append(path)
#     return paths


if __name__ == "__main__":
    import torch

    # ----------------------------
    # 1) Ray init (single process)
    # ----------------------------
    ray.init(ignore_reinit_error=True, include_dashboard=False)

    # ----------------------------
    # 2) Register custom CTDE model
    # ----------------------------
    register_cc_model()

    # ----------------------------
    # 3) Register env
    # ----------------------------
    ENV_NAME = "isaac_multi_vehicle_ctde"

    def env_creator(env_config):
        return MultiVehiclePathPlanningEnv(env_config)

    register_env(ENV_NAME, env_creator)

    # ----------------------------
    # 4) Env config
    # ----------------------------
    num_vehicles = 2
    # paths = make_dummy_paths(num_vehicles)

    env_config = {
        "num_vehicles": num_vehicles,
        "num_obstacles": 3,
        "map_usd": "/home/isuzu/Desktop/MapA.usd",
        "vehicle_usd": "/home/isuzu/Desktop/Truck1.usd",
        "obstacle_usd": "/home/isuzu/Desktop/Truck1.usd",
        "paths": None,
        "dt": 1,
        "sub_steps": 1,
        "collision_dist": 4.0,
        "waypoint_reach_dist": 1.5,
        "max_steps": 1000,

        # Set False to SEE the sim window
        "headless": False,

        # replanning
        "replan_cooldown": 100,

        # occupancy map (optional)
        "occupancy_map_path": "/home/isuzu/Desktop/omap.png",      # "/path/to/map.pgm"
        "occ_map_resolution": 0.05,
        "occ_map_origin": [-49.975, -0.975],

        # rewards
        "w_progress": 1.0,
        "w_collision": -20.0,
        "w_stop": -0.05,
        "w_replan": -10.0,
        "w_goal": 10.0,
        "w_time": -0.01,
    }


    # print("Testing environment creation...")
    # test_env = env_creator(env_config)
    # print("Environment created successfully")

    # obs, info = test_env.reset()
    # print(f"Reset successful. Obs keys: {obs.keys()}")
    # print(f"Obs shape for agent_0: obs={obs['agent_0']['obs'].shape}, global={obs['agent_0']['global_state'].shape}")

    # # Test one step
    # actions = {aid: 0 for aid in test_env.agents}  # All FOLLOW
    # obs, rewards, terminateds, truncateds, infos = test_env.step(actions)
    # print("Step successful")
    # print(f"Rewards: {rewards}")

    # test_env.close()
    # print("Test environment closed successfully. Proceeding to training...")

    # ----------------------------
    # 5) Multi-agent config (shared policy)
    # ----------------------------
    MODEL_CFG = {
        "custom_model": "cc_mappo_torch",
        "fcnet_hiddens": [256, 256],
    }

    policies = {
        "shared_policy": (None, None, None, {"model": MODEL_CFG}),
    }

    def policy_mapping_fn(agent_id, *args, **kwargs):
        return "shared_policy"

    num_gpus = 1 if torch.cuda.is_available() else 0

    # ----------------------------
    # 6) Build RLlib Algorithm (NO Tune)
    # ----------------------------
    # config = (
    #     PPOConfig()
    #     .environment(env=ENV_NAME, env_config=env_config)
    #     # IMPORTANT: keep 0 workers so Isaac Sim stays in this process (render works)
    #     .env_runners(
    #         num_env_runners=0,              # old num_rollout_workers
    #         rollout_fragment_length=200,
    #     )
    #     .training(
    #         gamma=0.99,
    #         lambda_=0.95,
    #         lr=3e-4,
    #         train_batch_size=4000,
    #         minibatch_size=512,
    #         num_epochs=10,
    #         clip_param=0.2,
    #         vf_clip_param=10.0,
    #         entropy_coeff=0.01,
    #         model=MODEL_CFG,
    #     )
    #     .resources(num_gpus=num_gpus)
    #     .framework("torch")
    #     .multi_agent(
    #         policies=policies,
    #         policy_mapping_fn=policy_mapping_fn,
    #         policies_to_train=["shared_policy"],
    #     )
    # )

    config = (
        PPOConfig()
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        .environment(env=ENV_NAME, env_config=env_config)
        .env_runners(
            num_env_runners=0,
            rollout_fragment_length=200,
        )
        .training(
            gamma=0.99,
            lambda_=0.95,
            lr=3e-4,
            train_batch_size=4000,
            minibatch_size=512,
            num_epochs=10,
            clip_param=0.2,
            vf_clip_param=10.0,
            entropy_coeff=0.01,
            model=MODEL_CFG,   # contains custom_model
        )
        .resources(num_gpus=num_gpus)
        .framework("torch")
        .multi_agent(
            policies=policies,
            policy_mapping_fn=policy_mapping_fn,
            policies_to_train=["shared_policy"],
        )
    )
    print(">>> before config.build()", flush=True)
    algo = config.build()
    print(">>> after config.build()", flush=True)

    # ----------------------------
    # 7) Training loop
    # ----------------------------
    out_dir = os.path.abspath("./checkpoints")
    os.makedirs(out_dir, exist_ok=True)

    iters = 2000
    save_every = 50

    try:
        for it in range(1, iters + 1):
            print(">>> before first train()", flush=True)
            result = algo.train()
            print(">>> after first train()", result.get("episode_reward_mean"), flush=True)

            # Key stats (safe prints)
            ep_rew_mean = result.get("episode_reward_mean", None)
            ep_len_mean = result.get("episode_len_mean", None)

            print(f"[iter {it:04d}] reward_mean={ep_rew_mean}  len_mean={ep_len_mean}")

            if it % save_every == 0:
                ckpt = algo.save(out_dir)
                print(f"Saved checkpoint: {ckpt}")

    finally:
        algo.stop()
        ray.shutdown()
