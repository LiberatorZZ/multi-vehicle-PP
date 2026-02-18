# MARL_env.py
"""
Multi-vehicle CTDE environment for RLlib + Isaac Sim.

Actions (Discrete 3)
--------------------
  FOLLOW  = 0   advance along current path
  STOP    = 1   hold position
  REPLAN  = 2   invoke Hybrid A* to compute a new collision-free path
                from current position to the ORIGINAL goal (last waypoint of
                the initial path).  The new path avoids:
                  • every cell that is occupied in the OccupancyMap
                  • every OTHER vehicle's current position (dynamic obstacle)
                  • every static obstacle's current position
                A replan cooldown prevents spamming.

Observation layout  (LOCAL_DIM = 15)
------------------------------------
  [0]  dx_goal          target_x   cur_x
  [1]  dy_goal          target_y   cur_y
  [2]  dist_goal        ||goal  pos||
  [3]  dyaw_goal        target_yaw  cur_yaw  (wrapped [-pi, pi])
  [4]  yaw              current heading (rad)
  [5]  progress         path_idx / (len(path)-1)  in [0, 1]
  [6]  speed            ||pos  prev_pos|| / (dt*sub_steps)
  [7]  dx_nearest_obs   relative x to closest static obstacle
  [8]  dy_nearest_obs   relative y to closest static obstacle
  [9]  dist_nearest_obs
  [10] dx_nearest_veh   relative x to closest OTHER vehicle
  [11] dy_nearest_veh   relative y to closest OTHER vehicle
  [12] dist_nearest_veh
  [13] action_prev      previous action taken (0 / 1 / 2)
  [14] time_ratio       step_count / max_steps  in [0, 1]

GLOBAL_STATE  (num_vehicles x 6)  -- critic input
  per agent: [x, y, yaw, dx_goal, dy_goal, progress]

How to plug in your occupancy map
----------------------------------
Option A - path string in env_config:
    env_config["occupancy_map_path"] = "/path/to/map.pgm"
    The env calls  NumpyOccupancyMap.from_pgm(...)  automatically.
    You must also set  env_config["occ_map_resolution"]  and
    env_config["occ_map_origin"]  = [x, y].

Option B - programmatic (after env construction):
    env = MultiVehiclePathPlanningEnv(config)
    env.set_occupancy_map(your_occ_map_instance)   # any OccupancyMap sub-class

Option C - do nothing.  If occ_map is None the planner falls back to a
    straight-line path (still avoids dynamic obstacles via the inflated set).
"""

import numpy as np
import math
from typing import Dict, Any, List, Tuple, Optional

import gymnasium as gym
from ray.rllib.env.multi_agent_env import MultiAgentEnv

from isaacsim import SimulationApp
# from isaacsim.core.api import SimulationContext
# from pxr import Gf

# from isaac_env import VehicleScene, yaw_to_quatf, quatf_to_yaw_deg, ENABLE_ROS
from hybrid_astar import hybrid_astar, OccupancyMap, NumpyOccupancyMap

# ---------------------------------------------------------------------------
# Action constants
# ---------------------------------------------------------------------------
FOLLOW, STOP, REPLAN = 0, 1, 2

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def wrap_yaw_pi(yaw: float) -> float:
    """Wrap angle into (-pi, pi]."""
    return (yaw + math.pi) % (2 * math.pi) - math.pi


class MultiVehiclePathPlanningEnv(MultiAgentEnv):
    """
    RLlib MultiAgentEnv -- CTDE (Centralised Training, Decentralised Execution).
    Actor uses LOCAL obs; Critic additionally uses GLOBAL_STATE.
    """

    # ------------------------------------------------------------------
    # Dimension constants  --  must stay in sync with the docstring above
    # ------------------------------------------------------------------
    LOCAL_DIM  = 15
    GLOBAL_PER = 6   # per-agent slice in global_state

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.sim_app = SimulationApp({"headless": bool(config.get("headless", True))})

        # now Kit is booted → safe to import Kit-provided modules
        from isaacsim.core.api import SimulationContext
        from isaac_env import VehicleScene, yaw_to_quatf, quatf_to_yaw_deg, ENABLE_ROS
        from pxr import Gf

        self.Gf = Gf
        self.yaw_to_quatf = yaw_to_quatf
        self.quatf_to_yaw_deg = quatf_to_yaw_deg
        
        self.sim_ctx = SimulationContext(stage_units_in_meters=1.0)



        # ==============================================================
        # Config
        # ==============================================================
        self.num_vehicles:  int = int(config.get("num_vehicles", 2))
        self.num_obstacles: int = int(config.get("num_obstacles", 2))

        self.map_usd:      str = config["map_usd"]
        self.vehicle_usd:  str = config["vehicle_usd"]
        self.obstacle_usd: str = config.get("obstacle_usd", None)

        # # paths[i] = [(x, y, yaw_rad), ...]  --  initial paths
        # self.paths: List[List[Tuple[float, float, float]]] = [
        #     list(p) for p in config["paths"]          # deep-copy so replan doesn't mutate config
        # ]

        # Paths: can be provided or generated randomly
        if "paths" in config and config["paths"] is not None:
            # User-provided paths
            self.paths = [list(p) for p in config["paths"]]
            self._use_random_paths = False
            print("[MARL_env] Using user-provided paths")
        else:
            # Will generate random paths on first reset
            self.paths = None
            self._use_random_paths = True
            print("[MARL_env] Will generate random paths on each reset")

        # Keep a copy of each agent's ORIGINAL goal (last waypoint).
        # REPLAN always targets this goal regardless of how many times
        # # the path has been replaced.
        # self._original_goals: List[Tuple[float, float, float]] = [
        #     p[-1] for p in self.paths
        # ]
        # # Also keep the original initial paths so reset() can restore them.
        # self._initial_paths: List[List[Tuple[float, float, float]]] = [
        #     list(p) for p in self.paths
        # ]

        # Store initial paths (will be set after first path generation)
        if not self._use_random_paths:
            self._initial_paths = [list(p) for p in self.paths]
            self._original_goals = [(p[-1][0], p[-1][1], p[-1][2]) for p in self.paths]
        else:
            self._initial_paths = None
            self._original_goals = None

        self.dt:               float = float(config.get("dt", 0.02))
        self.sub_steps:        int   = int(config.get("sub_steps", 5))
        self.collision_dist:   float = float(config.get("collision_dist", 4.0))
        self.waypoint_reach_dist: float = float(config.get("waypoint_reach_dist", 1.5))
        self.max_steps:        int   = int(config.get("max_steps", 500))

        # -- replan config --
        self.replan_cooldown:  int   = int(config.get("replan_cooldown", 5))

        # -- rewards --
        self.w_progress:  float = float(config.get("w_progress",  1.0))
        self.w_collision: float = float(config.get("w_collision", -20.0))
        self.w_stop:      float = float(config.get("w_stop",      -0.05))
        self.w_replan:    float = float(config.get("w_replan",    -0.3))
        self.w_goal:      float = float(config.get("w_goal",      10.0))
        self.w_time:      float = float(config.get("w_time",      -0.01))

        # ==============================================================
        # Occupancy map  --  loaded here; can also be set later via
        #   env.set_occupancy_map(...)
        # ==============================================================
        self.occ_map: Optional[OccupancyMap] = None
        self._try_load_occupancy_map(config)

        # ==============================================================
        # Isaac Sim -- single process  (num_rollout_workers=0)
        # ==============================================================
        # self.sim_app = SimulationApp({"headless": bool(config.get("headless", True))})
        if ENABLE_ROS:
            import omni
            from isaacsim.core.utils import extensions
            extensions.enable_extension("isaacsim.ros2.bridge")
            self.sim_app.update()

        # self.sim_ctx = SimulationContext(stage_units_in_meters=1.0)

        self.scene = VehicleScene(
            app=self.sim_app,
            sim_ctx=self.sim_ctx,
            map_usd=self.map_usd,
            vehicle_usd=self.vehicle_usd,
            obstacle_usd=self.obstacle_usd,
            vehicle_pose_topic_prefix="/vehicle_pose",
        )

        # ==============================================================
        # Agent ids
        # ==============================================================
        self.agents          = [f"agent_{i}" for i in range(self.num_vehicles)]
        self.possible_agents = self.agents[:]

        # ==============================================================
        # Spaces
        # ==============================================================
        global_dim = self.num_vehicles * self.GLOBAL_PER

        self.single_obs_space = gym.spaces.Dict({
            "obs":          gym.spaces.Box(-np.inf, np.inf, shape=(self.LOCAL_DIM,), dtype=np.float32),
            "global_state": gym.spaces.Box(-np.inf, np.inf, shape=(global_dim,),    dtype=np.float32),
        })
        self.single_act_space = gym.spaces.Discrete(3)   # FOLLOW | STOP | REPLAN

        self.observation_space = gym.spaces.Dict({a: self.single_obs_space for a in self.agents})
        self.action_space      = gym.spaces.Dict({a: self.single_act_space for a in self.agents})

        # ==============================================================
        # Episode state  --  allocated once, reset every episode
        # ==============================================================
        self.step_count       = 0
        self.path_idx         = np.zeros(self.num_vehicles, dtype=np.int32)
        self.last_progress    = np.zeros(self.num_vehicles, dtype=np.float32)
        self.prev_pos         = np.zeros((self.num_vehicles, 2), dtype=np.float32)
        self.prev_action      = np.zeros(self.num_vehicles, dtype=np.float32)
        self._goal_reached    = np.zeros(self.num_vehicles, dtype=bool)
        self._agent_done      = np.zeros(self.num_vehicles, dtype=bool)
        self._replan_cooldown_counter = np.zeros(self.num_vehicles, dtype=np.int32)

        # static obstacle xy cache  --  rebuilt on reset
        self._obstacle_xy: np.ndarray = np.zeros((self.num_obstacles, 2), dtype=np.float32)

        self._spawned = False

    # ==================================================================
    # Occupancy-map loading / setting
    # ==================================================================
    def _try_load_occupancy_map(self, config: Dict[str, Any]):
        """
        If env_config contains "occupancy_map_path", load it automatically.
        You MUST also provide "occ_map_resolution" and "occ_map_origin" = [x, y].
        """
        pgm_path = config.get("occupancy_map_path", None)
        if pgm_path is None:
            print("[MARL_env] No occupancy_map_path in config.  "
                  "REPLAN will use straight-line fallback unless you call "
                  "env.set_occupancy_map(...) before training.")
            return

        resolution = float(config.get("occ_map_resolution", 1.0))
        origin     = tuple(config.get("occ_map_origin", [0.0, 0.0]))
        try:
            self.occ_map = NumpyOccupancyMap.from_pgm(pgm_path,
                                                      resolution=resolution,
                                                      origin=origin)
            print(f"[MARL_env] Loaded occupancy map from {pgm_path}  "
                  f"(res={resolution}, origin={origin}).")
        except Exception as e:
            print(f"[MARL_env] ERROR loading occupancy map: {e}")
            self.occ_map = None

    def set_occupancy_map(self, occ_map: OccupancyMap):
        """
        Programmatic hook.  Pass any OccupancyMap sub-class instance here
        BEFORE reset() / training starts.

            env.set_occupancy_map(my_map)
        """
        self.occ_map = occ_map
        print("[MARL_env] Occupancy map set programmatically.")

    # ==================================================================
    # Internal helpers  --  pose / target / progress
    # ==================================================================
    def _get_vehicle_pose_xyyaw(self, i: int) -> Tuple[float, float, float]:
        """Read (x, y, yaw_rad) from the USD prim's live transform."""
        prim_path = self.scene.vehicle_prim_path_list[i]
        t = self.scene.vehicle_t_ops[prim_path].Get()
        q = self.scene.vehicle_r_ops[prim_path].Get()
        yaw_rad = math.radians(self.quatf_to_yaw_deg(q))
        return float(t[0]), float(t[1]), wrap_yaw_pi(yaw_rad)

    def _set_vehicle_pose_xyyaw(self, i: int, x: float, y: float, yaw_rad: float):
        prim_path = self.scene.vehicle_prim_path_list[i]
        self.scene.vehicle_t_ops[prim_path].Set(self.Gf.Vec3d(float(x), float(y), 1.5))
        self.scene.vehicle_r_ops[prim_path].Set(self.yaw_to_quatf(math.degrees(float(yaw_rad))))

    def _target_xyyaw(self, i: int) -> Tuple[float, float, float]:
        idx = min(int(self.path_idx[i]), len(self.paths[i]) - 1)
        x, y, yaw = self.paths[i][idx]
        return float(x), float(y), float(yaw)

    def _progress(self, i: int) -> float:
        return float(self.path_idx[i]) / float(max(1, len(self.paths[i]) - 1))

    # ==================================================================
    # Obstacle arrays  --  cache + merge helpers
    # ==================================================================
    def _refresh_obstacle_xy(self):
        """Pull static obstacle positions from USD into the numpy cache."""
        for j, prim_path in enumerate(self.scene.obstacle_prim_path_list):
            t = self.scene.obstacle_t_ops[prim_path].Get()
            self._obstacle_xy[j, 0] = float(t[0])
            self._obstacle_xy[j, 1] = float(t[1])

    def _build_dynamic_obstacle_array(self, exclude_agent: int) -> np.ndarray:
        """
        Merge static obstacles  +  all OTHER vehicles into a single (N, 2) array.
        This is what gets handed to hybrid_astar as dynamic_obs_xy.

        Parameters
        ----------
        exclude_agent : int
            Index of the agent that is replanning -- its OWN position must NOT
            be in the obstacle list.
        """
        parts: List[np.ndarray] = []

        # 1. static obstacles (from Isaac Sim scene)
        if self.num_obstacles > 0:
            parts.append(self._obstacle_xy.copy())           # (N_obs, 2)

        # 2. all OTHER vehicles
        for j in range(self.num_vehicles):
            if j == exclude_agent:
                continue
            xj, yj, _ = self._get_vehicle_pose_xyyaw(j)
            parts.append(np.array([[xj, yj]], dtype=np.float32))

        if len(parts) == 0:
            return np.zeros((0, 2), dtype=np.float32)
        return np.vstack(parts)                              # (N_total, 2)

    # ==================================================================
    # Nearest-neighbour helpers  --  for observation features
    # ==================================================================
    def _nearest_obstacle(self, x: float, y: float) -> Tuple[float, float, float]:
        """(dx, dy, dist) to closest static obstacle.  (0, 0, 1e6) if none."""
        if self.num_obstacles == 0:
            return 0.0, 0.0, 1e6
        diff  = self._obstacle_xy - np.array([x, y], dtype=np.float32)
        dists = np.linalg.norm(diff, axis=1)
        idx   = int(np.argmin(dists))
        return float(diff[idx, 0]), float(diff[idx, 1]), float(dists[idx])

    def _nearest_vehicle(self, i: int) -> Tuple[float, float, float]:
        """(dx, dy, dist) to closest OTHER vehicle.  (0, 0, 1e6) if alone."""
        xi, yi, _ = self._get_vehicle_pose_xyyaw(i)
        best_dist, best_dx, best_dy = 1e6, 0.0, 0.0
        for j in range(self.num_vehicles):
            if j == i:
                continue
            xj, yj, _ = self._get_vehicle_pose_xyyaw(j)
            dx, dy    = xj - xi, yj - yi
            d         = math.hypot(dx, dy)
            if d < best_dist:
                best_dist, best_dx, best_dy = d, dx, dy
        return best_dx, best_dy, best_dist

    # ==================================================================
    # Observation builders
    # ==================================================================
    def _build_global_state(self) -> np.ndarray:
        parts = []
        for i in range(self.num_vehicles):
            x, y, yaw     = self._get_vehicle_pose_xyyaw(i)
            tx, ty, _     = self._target_xyyaw(i)
            prog          = self._progress(i)
            parts.append([x, y, yaw, tx - x, ty - y, prog])
        return np.asarray(parts, dtype=np.float32).reshape(-1)

    def _build_obs(self) -> Dict[str, Dict[str, np.ndarray]]:
        gs  = self._build_global_state()
        obs = {}
        for i, aid in enumerate(self.agents):
            x, y, yaw         = self._get_vehicle_pose_xyyaw(i)
            tx, ty, tyaw      = self._target_xyyaw(i)
            prog              = self._progress(i)

            dx_goal   = tx - x
            dy_goal   = ty - y
            dist_goal = math.hypot(dx_goal, dy_goal)
            dyaw_goal = wrap_yaw_pi(tyaw - yaw)

            prev_x, prev_y = float(self.prev_pos[i, 0]), float(self.prev_pos[i, 1])
            speed = math.hypot(x - prev_x, y - prev_y) / max(self.dt * self.sub_steps, 1e-8)

            dx_obs, dy_obs, dist_obs = self._nearest_obstacle(x, y)
            dx_veh, dy_veh, dist_veh = self._nearest_vehicle(i)

            time_ratio = float(self.step_count) / float(max(self.max_steps, 1))

            local = np.array([
                dx_goal, dy_goal, dist_goal, dyaw_goal,
                yaw, prog, speed,
                dx_obs, dy_obs, dist_obs,
                dx_veh, dy_veh, dist_veh,
                float(self.prev_action[i]),
                time_ratio,
            ], dtype=np.float32)

            obs[aid] = {"obs": local, "global_state": gs}
        return obs

    # ==================================================================
    # Collision detection
    # ==================================================================
    def _check_collisions(self) -> np.ndarray:
        """
        (num_vehicles,) bool -- True if that vehicle touches anything.
        Checks:  vehicle<->vehicle  AND  vehicle<->static_obstacle.
        """
        cols = np.zeros(self.num_vehicles, dtype=bool)

        positions = np.array(
            [self._get_vehicle_pose_xyyaw(i)[:2] for i in range(self.num_vehicles)],
            dtype=np.float32,
        )

        # vehicle <-> vehicle
        for i in range(self.num_vehicles):
            for j in range(i + 1, self.num_vehicles):
                if np.linalg.norm(positions[i] - positions[j]) < self.collision_dist:
                    cols[i] = True
                    cols[j] = True

        # vehicle <-> static obstacle
        if self.num_obstacles > 0:
            for i in range(self.num_vehicles):
                diffs = self._obstacle_xy - positions[i]
                dists = np.linalg.norm(diffs, axis=1)
                if np.any(dists < self.collision_dist):
                    cols[i] = True

        return cols

    # ==================================================================
    # REPLAN logic
    # ==================================================================
    def _do_replan(self, i: int) -> bool:
        """
        Attempt to compute a new path for agent *i* from its current pose
        to its original goal, avoiding all other vehicles + static obstacles.

        Returns True if a new path was successfully installed.
        """
        # --- cooldown guard ---
        if self._replan_cooldown_counter[i] > 0:
            print(f"[MARL_env] agent_{i} REPLAN blocked by cooldown "
                  f"({self._replan_cooldown_counter[i]} steps left).")
            return False

        # --- current pose  --  this is the new start ---
        cur_x, cur_y, cur_yaw = self._get_vehicle_pose_xyyaw(i)
        start = (cur_x, cur_y, cur_yaw)

        # --- original goal (never changes) ---
        goal = self._original_goals[i]

        # --- merged obstacle array: static + all other vehicles ---
        dyn_obs = self._build_dynamic_obstacle_array(exclude_agent=i)

        # --- call the planner ---
        new_path = hybrid_astar(
            start=start,
            goal=goal,
            occ_map=self.occ_map,            # None -> straight-line fallback inside planner
            dynamic_obs_xy=dyn_obs,
            collision_radius=self.collision_dist,
        )

        # print("new_path is", new_path)
        
        if new_path is None or len(new_path) < 2:
            print(f"[MARL_env] agent_{i} REPLAN failed -- no path returned.")
            return False

        # --- install new path & reset index ---
        self.paths[i]    = new_path
        self.path_idx[i] = 0
        self.last_progress[i] = 0.0

        # --- arm cooldown ---
        self._replan_cooldown_counter[i] = self.replan_cooldown

        print(f"[MARL_env] agent_{i} REPLAN success -- new path has {len(new_path)} waypoints.")
        return True

    # ==================================================================
    # random initial path
    # ==================================================================
    def _generate_random_paths(self) -> List[List[Tuple[float, float, float]]]:
        """
        Per-episode random start/goal and initial paths via Hybrid A*.

        Assumes:
        - vehicles already placed in USD (scene.setup_vehicle_ops done)
        - obstacles already placed in USD (scene.setup_obstacle_ops done)
        - self._obstacle_xy cache is refreshed
        """
        import random

        n = self.num_vehicles

        # pick unique goals (you can allow repeats if you want by using random.choices)
        if len(self.scene.goal_candidates) < n:
            raise RuntimeError(f"Not enough goal candidates ({len(self.scene.goal_candidates)}) for {n} vehicles")

        chosen_goals = random.sample(self.scene.goal_candidates, k=n)

        paths: List[List[Tuple[float, float, float]]] = []
        self._original_goals = []

        print(f"\n[MARL_env] Generating {n} random initial paths with Hybrid A* ...")

        for i in range(n):
            # start pose comes from the spawned USD prim
            sx, sy, syaw = self._get_vehicle_pose_xyyaw(i)  # yaw is already rad :contentReference[oaicite:6]{index=6}

            gx, gy = chosen_goals[i]["pos"]
            gyaw = math.radians(float(chosen_goals[i]["yaw_deg"]))

            start = (sx, sy, syaw)
            goal  = (float(gx), float(gy), float(gyaw))
            self._original_goals.append(goal)

            # static + other vehicles as dynamic obstacles
            dyn_obs = self._build_dynamic_obstacle_array(exclude_agent=i)

            print(f"  agent_{i}: start=({sx:.1f},{sy:.1f},{syaw:.2f}rad) -> goal=({gx:.1f},{gy:.1f},{gyaw:.2f}rad)")

            path = hybrid_astar(
                start=start,
                goal=goal,
                occ_map=self.occ_map,
                dynamic_obs_xy=dyn_obs,
                collision_radius=self.collision_dist,
            )  # signature matches planner :contentReference[oaicite:7]{index=7}

            if path is None or len(path) < 2:
                print(f"    WARNING: Hybrid A* failed for agent_{i}. Using straight-line fallback.")
                path = []
                num_waypoints = 40
                for k in range(num_waypoints):
                    t = k / (num_waypoints - 1)
                    x = start[0] + t * (goal[0] - start[0])
                    y = start[1] + t * (goal[1] - start[1])
                    yaw = start[2] + t * (goal[2] - start[2])
                    path.append((x, y, yaw))

            paths.append(path)

        print("[MARL_env] Initial path generation done.\n")
        return paths


    # ==================================================================
    # RLlib API
    # ==================================================================
    def _reset_impl(self, *, seed=None, options=None):
        # print("[MARL_env] >>> reset() entered", flush=True)
        super().reset(seed=seed)

        # --- first-time asset load ---
        if not self._spawned:
            print("[MARL_env] >>> 1", flush=True)
            self.scene.load_assets(self.num_vehicles, self.num_obstacles)
            print("[MARL_env] >>> 2", flush=True)
            self.scene.setup_vehicle_ops(apply_initial_pose=True)
            print("[MARL_env] >>> 3", flush=True)
            self.scene.setup_obstacle_ops(apply_initial_pose=True)
            print("[MARL_env] >>> 4", flush=True)
            self.scene.set_initial_camera_view()
            # self.scene.set_camera_light()
            self._spawned = True
        else:
            print("[MARL_env] >>> 5", flush=True)
            self.sim_ctx.reset()
            # re-randomise static obstacles every episode
            print("[MARL_env] >>> 6", flush=True)
            self.scene.setup_obstacle_ops(apply_initial_pose=True)
            # if self._use_random_paths and self._spawned:
            self.scene.setup_vehicle_ops(apply_initial_pose=True)

        # --- reset episode bookkeeping ---
        self.step_count                  = 0
        self.path_idx[:]                 = 0
        self.last_progress[:]            = 0.0
        self._goal_reached[:]            = False
        self._agent_done[:]              = False
        self.prev_action[:]              = 0.0
        self._replan_cooldown_counter[:] = 0

        # --- randomize vehicles too (each episode) ---
        # first episode already did it in setup_vehicle_ops, but do it every episode when random paths are enabled
        # if self._use_random_paths and self._spawned:
        #     print("[MARL_env] >>> 5", flush=True)
        #     self.scene.setup_vehicle_ops(apply_initial_pose=True)
        #     print("[MARL_env] >>> 6", flush=True)

        # --- refresh static obstacle cache (obstacles already randomized above) ---
        self._refresh_obstacle_xy()

        if self._use_random_paths:
            # generate per-episode paths/goals using Hybrid A*
            self.paths = self._generate_random_paths()
            for i in range(self.num_vehicles):
                if self.paths[i] is None or len(self.paths[i]) == 0:
                    raise RuntimeError(f"Empty path for agent_{i} after random generation.")


            # reset indices and "spawn" vehicles to the first waypoint (optional but consistent)
            for i in range(self.num_vehicles):
                x0, y0, yaw0 = self.paths[i][0]
                self._set_vehicle_pose_xyyaw(i, x0, y0, float(yaw0))
                self.prev_pos[i] = [x0, y0]

        else:
            # fixed-path mode (original behavior)
            self.paths = [list(p) for p in self._initial_paths]
            for i in range(self.num_vehicles):
                x0, y0, yaw0 = self.paths[i][0]
                self._set_vehicle_pose_xyyaw(i, x0, y0, float(yaw0))
                self.prev_pos[i] = [x0, y0]

        # # --- refresh static obstacle cache ---
        # self._refresh_obstacle_xy()
        print("[MARL_env] >>> reset() before settle", flush=True)
        # --- settle physics ---
        for _ in range(5):
            self.sim_ctx.step()
        print("[MARL_env] >>> reset() leaving", flush=True)

        obs  = self._build_obs()
        info = {a: {} for a in self.agents}
        return obs, info

    def reset(self, *, seed=None, options=None):
        print("[MARL_env] >>> reset() entered", flush=True)
        try:
            return self._reset_impl(seed=seed, options=options)
        except Exception as e:
            print("[MARL_env] !!! reset() exception !!!", flush=True)
            print(traceback.format_exc(), flush=True)
            raise


    # ------------------------------------------------------------------
    def step(self, action_dict: Dict[str, int]):
        print("[MARL_env] >>> step() entered", flush=True)
        self.step_count += 1

        # ============================================================
        # 1.  Snapshot previous positions  --  used for speed feature
        # ============================================================
        for i in range(self.num_vehicles):
            x, y, _ = self._get_vehicle_pose_xyyaw(i)
            self.prev_pos[i] = [x, y]

        # ============================================================
        # 2.  Tick cooldown counters
        # ============================================================
        for i in range(self.num_vehicles):
            if self._replan_cooldown_counter[i] > 0:
                self._replan_cooldown_counter[i] -= 1

        # ============================================================
        # 3.  Process actions
        #     FOLLOW  -> sub-stepped lerp toward current waypoint
        #     STOP    -> hold
        #     REPLAN  -> run Hybrid A*, install new path if successful
        # ============================================================
        replan_success = np.zeros(self.num_vehicles, dtype=bool)

        for i, aid in enumerate(self.agents):
            print(f"========= agent, {i}, ==========")
            act = int(action_dict.get(aid, FOLLOW))
            self.prev_action[i] = float(act)

            if self._agent_done[i]:
                continue

            # ---------- REPLAN ----------
            if act == REPLAN:
                replan_success[i] = self._do_replan(i)
                print("replan")
                # whether it succeeded or not, this step is consumed by
                # the replan decision -- no movement this tick.
                continue

            # ---------- STOP ----------
            if act == STOP:
                print("stop")
                continue

            # ---------- FOLLOW ----------
            print("follow")
            cur_x, cur_y, cur_yaw = self._get_vehicle_pose_xyyaw(i)
            
            tgt_x, tgt_y, tgt_yaw = self._target_xyyaw(i)
            print(f"cur states,{i} ,{cur_x}, {cur_y}, {cur_yaw}")
            print(f"tar states, {i} {tgt_x}, {tgt_y}, {tgt_yaw}")
            dx   = tgt_x - cur_x
            dy   = tgt_y - cur_y
            dist = math.hypot(dx, dy)
            print(f"dis, {i} {dist}")

            if dist < 1e-6:
                # already at waypoint -- advance index
                new_idx = int(self.path_idx[i]) + 1
                if new_idx < len(self.paths[i]):
                    self.path_idx[i] = new_idx
                continue

            step_move = dist / max(self.sub_steps, 1)

            for _ in range(self.sub_steps):
                cur_x, cur_y, cur_yaw = self._get_vehicle_pose_xyyaw(i)
                tgt_x, tgt_y, tgt_yaw = self._target_xyyaw(i)

                dx   = tgt_x - cur_x
                dy   = tgt_y - cur_y
                dist = math.hypot(dx, dy)
                if dist < 1e-6:
                    break

                move    = min(step_move, dist)
                new_x   = cur_x + (dx / dist) * move
                new_y   = cur_y + (dy / dist) * move

                dyaw    = wrap_yaw_pi(tgt_yaw - cur_yaw)
                frac    = move / dist
                new_yaw = wrap_yaw_pi(cur_yaw + dyaw * frac)

                self._set_vehicle_pose_xyyaw(i, new_x, new_y, new_yaw)
                # print("new_states", new_x, new_y, new_yaw)
                self.sim_ctx.step(render=True)

            # advance waypoint if close enough
            cur_x, cur_y, _ = self._get_vehicle_pose_xyyaw(i)
            tgt_x, tgt_y, _ = self._target_xyyaw(i)
            if math.hypot(tgt_x - cur_x, tgt_y - cur_y) < self.waypoint_reach_dist:
                new_idx = int(self.path_idx[i]) + 1
                if new_idx < len(self.paths[i]):
                    self.path_idx[i] = new_idx

        # ============================================================
        # 4.  Collision check  (after all movement is done)
        # ============================================================
        collision_flags = self._check_collisions()

        # ============================================================
        # 5.  Rewards / dones / truncateds
        # ============================================================
        rewards     = {}
        terminateds = {}
        truncateds  = {}
        infos       = {}

        for i, aid in enumerate(self.agents):
            prog       = self._progress(i)
            delta_prog = prog - float(self.last_progress[i])
            self.last_progress[i] = prog

            r = 0.0

            # --- progress ---
            r += self.w_progress * delta_prog

            # --- action-specific penalties ---
            act = int(action_dict.get(aid, FOLLOW))
            if act == STOP:
                r += self.w_stop
            elif act == REPLAN:
                r += self.w_replan   # always paid; success gives progress later

            # --- time penalty ---
            r += self.w_time

            # --- collision ---
            if collision_flags[i]:
                r += self.w_collision

            # --- goal (one-shot) ---
            at_goal = (int(self.path_idx[i]) >= len(self.paths[i]) - 1)
            if at_goal and not self._goal_reached[i]:
                r += self.w_goal
                self._goal_reached[i] = True

            rewards[aid] = float(r)

            # --- per-agent termination ---
            done_collision = bool(collision_flags[i])
            done_goal      = at_goal
            self._agent_done[i] = done_collision or done_goal

            terminateds[aid] = bool(self._agent_done[i])
            # truncateds[aid]  = bool(self.step_count >= self.max_steps)
            truncateds[aid]  = bool((self.step_count >= self.max_steps) and (not terminateds[aid]))

            infos[aid] = {
                "progress":       prog,
                "collision":      done_collision,
                "goal":           done_goal,
                "replan_success": bool(replan_success[i]),
            }

        # __all__ -- episode ends when ALL agents are individually done
        all_done      = all(terminateds[a] for a in self.agents)
        all_truncated = any(truncateds[a]  for a in self.agents)
        # terminateds["__all__"] = any(collision_flags)
        terminateds["__all__"] = bool(any(collision_flags)) or all_done
        # truncateds["__all__"]  = all_truncated and not all_done
        truncateds["__all__"]  = (self.step_count >= self.max_steps) and (not terminateds["__all__"])

        obs = self._build_obs()
        if terminateds.get("__all__") or truncateds.get("__all__"):
            print("\n================ EPISODE END ================", flush=True)
            print(f"[dbg] step={self.step_count}", flush=True)
            print(f"[dbg] __all__ terminated={terminateds.get('__all__')} truncated={truncateds.get('__all__')}", flush=True)

            # 打印碰撞标志（如果有）
            try:
                print(f"[dbg] collision_flags={list(collision_flags)}", flush=True)
            except Exception:
                pass

            # 每个 agent 的状态
            for a in self.agents:
                print(
                    f"[dbg] {a}: term={terminateds.get(a)} trunc={truncateds.get(a)} "
                    f"goal={infos[a].get('goal')} collision={infos[a].get('collision')} progress={infos[a].get('progress')} rewards={rewards.get(a)}",
                    flush=True
                )
            print("============================================\n", flush=True)


        return obs, rewards, terminateds, truncateds, infos

    # ------------------------------------------------------------------
    def close(self):
        try:
            self.scene.shutdown_ros()
        except Exception:
            pass
        try:
            self.sim_app.close()
        except Exception:
            pass
