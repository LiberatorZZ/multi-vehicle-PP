# MARL_env_revised.py
# Key fixes:
# - On episode reset, STOP timeline before teleporting RigidBodies, then PLAY again.
# - Use VehicleScene.get/set_* APIs (RigidPrimView teleport) instead of directly poking XformOps.
# - Add robust traceback printing so reset/step errors are visible.
# - Avoid render=True inside inner substeps (can be expensive/unnecessary for headless).

import numpy as np
import math
import traceback
from typing import Dict, Any, List, Tuple, Optional

import gymnasium as gym
from ray.rllib.env.multi_agent_env import MultiAgentEnv

from isaacsim import SimulationApp
from hybrid_astar import hybrid_astar, OccupancyMap, NumpyOccupancyMap

# Action constants
FOLLOW, STOP, REPLAN = 0, 1, 2


def wrap_yaw_pi(yaw: float) -> float:
    """Wrap angle into (-pi, pi]."""
    return (yaw + math.pi) % (2 * math.pi) - math.pi


class MultiVehiclePathPlanningEnv(MultiAgentEnv):
    LOCAL_DIM = 15
    GLOBAL_PER = 6

    def __init__(self, config: Dict[str, Any]):
        super().__init__()

        self.headless = bool(config.get("headless", True))
        self.sim_app = SimulationApp({"headless": self.headless})

        # Kit booted -> safe to import
        from isaacsim.core.api import SimulationContext
        from isaac_env_revised_v2 import VehicleScene, yaw_to_quatf, quatf_to_yaw_deg, ENABLE_ROS
        from pxr import Gf

        self.Gf = Gf
        self.yaw_to_quatf = yaw_to_quatf
        self.quatf_to_yaw_deg = quatf_to_yaw_deg

        self.sim_ctx = SimulationContext(stage_units_in_meters=1.0)

        # timeline handle (for safe reset/teleport)
        try:
            import omni.timeline
            self._timeline = omni.timeline.get_timeline_interface()
        except Exception:
            self._timeline = None

        # ---------------- Config ----------------
        self.num_vehicles: int = int(config.get("num_vehicles", 2))
        self.num_obstacles: int = int(config.get("num_obstacles", 2))

        self.map_usd: str = config["map_usd"]
        self.vehicle_usd: str = config["vehicle_usd"]
        self.obstacle_usd: str = config.get("obstacle_usd", None)

        if "paths" in config and config["paths"] is not None:
            self.paths = [list(p) for p in config["paths"]]
            self._use_random_paths = False
            print("[MARL_env] Using user-provided paths")
            self._initial_paths = [list(p) for p in self.paths]
            self._original_goals = [(p[-1][0], p[-1][1], p[-1][2]) for p in self.paths]
        else:
            self.paths = None
            self._use_random_paths = True
            print("[MARL_env] Will generate random paths on each reset")
            self._initial_paths = None
            self._original_goals = None

        self.dt: float = float(config.get("dt", 0.02))
        self.sub_steps: int = int(config.get("sub_steps", 5))
        self.collision_dist: float = float(config.get("collision_dist", 4.0))
        self.waypoint_reach_dist: float = float(config.get("waypoint_reach_dist", 1.5))
        self.max_steps: int = int(config.get("max_steps", 500))
        self.replan_cooldown: int = int(config.get("replan_cooldown", 5))

        # rewards
        self.w_progress: float = float(config.get("w_progress", 1.0))
        self.w_collision: float = float(config.get("w_collision", -20.0))
        self.w_stop: float = float(config.get("w_stop", -0.05))
        self.w_replan: float = float(config.get("w_replan", -0.3))
        self.w_goal: float = float(config.get("w_goal", 10.0))
        self.w_time: float = float(config.get("w_time", -0.01))

        # Occupancy map
        self.occ_map: Optional[OccupancyMap] = None
        self._try_load_occupancy_map(config)

        # Isaac scene
        if ENABLE_ROS:
            from isaacsim.core.utils import extensions
            extensions.enable_extension("isaacsim.ros2.bridge")
            self.sim_app.update()

        self.scene = VehicleScene(
            app=self.sim_app,
            sim_ctx=self.sim_ctx,
            map_usd=self.map_usd,
            vehicle_usd=self.vehicle_usd,
            obstacle_usd=self.obstacle_usd,
            vehicle_pose_topic_prefix="/vehicle_pose",
        )

        # agents
        self.agents = [f"agent_{i}" for i in range(self.num_vehicles)]
        self.possible_agents = self.agents[:]

        # spaces
        global_dim = self.num_vehicles * self.GLOBAL_PER
        self.single_obs_space = gym.spaces.Dict({
            "obs": gym.spaces.Box(-np.inf, np.inf, shape=(self.LOCAL_DIM,), dtype=np.float32),
            "global_state": gym.spaces.Box(-np.inf, np.inf, shape=(global_dim,), dtype=np.float32),
        })
        self.single_act_space = gym.spaces.Discrete(3)

        self.observation_space = gym.spaces.Dict({a: self.single_obs_space for a in self.agents})
        self.action_space = gym.spaces.Dict({a: self.single_act_space for a in self.agents})

        # episode state
        self.step_count = 0
        self.path_idx = np.zeros(self.num_vehicles, dtype=np.int32)
        self.last_progress = np.zeros(self.num_vehicles, dtype=np.float32)
        self.prev_pos = np.zeros((self.num_vehicles, 2), dtype=np.float32)
        self.prev_action = np.zeros(self.num_vehicles, dtype=np.float32)
        self._goal_reached = np.zeros(self.num_vehicles, dtype=bool)
        self._agent_done = np.zeros(self.num_vehicles, dtype=bool)
        self._replan_cooldown_counter = np.zeros(self.num_vehicles, dtype=np.int32)

        self._obstacle_xy = np.zeros((self.num_obstacles, 2), dtype=np.float32)

        self._spawned = False

    # ---------------- Occupancy map ----------------
    def _try_load_occupancy_map(self, config: Dict[str, Any]):
        pgm_path = config.get("occupancy_map_path", None)
        if pgm_path is None:
            print("[MARL_env] No occupancy_map_path in config.")
            return
        resolution = float(config.get("occ_map_resolution", 1.0))
        origin = tuple(config.get("occ_map_origin", [0.0, 0.0]))
        try:
            self.occ_map = NumpyOccupancyMap.from_pgm(pgm_path, resolution=resolution, origin=origin)
            print(f"[MARL_env] Loaded occupancy map from {pgm_path} (res={resolution}, origin={origin}).")
        except Exception as e:
            print(f"[MARL_env] ERROR loading occupancy map: {e}")
            self.occ_map = None

    # ---------------- Pose helpers ----------------
    def _get_vehicle_pose_xyyaw(self, i: int) -> Tuple[float, float, float]:
        t, q = self.scene.get_vehicle_pose(i)
        yaw_rad = math.radians(self.quatf_to_yaw_deg(q))
        return float(t[0]), float(t[1]), wrap_yaw_pi(yaw_rad)

    def _set_vehicle_pose_xyyaw(self, i: int, x: float, y: float, yaw_rad: float):
        pos = self.Gf.Vec3d(float(x), float(y), 1.5)
        quat = self.yaw_to_quatf(math.degrees(float(yaw_rad)))
        self.scene.set_vehicle_pose(i, pos, quat)

    def _target_xyyaw(self, i: int) -> Tuple[float, float, float]:
        idx = min(int(self.path_idx[i]), len(self.paths[i]) - 1)
        x, y, yaw = self.paths[i][idx]
        return float(x), float(y), float(yaw)

    def _progress(self, i: int) -> float:
        return float(self.path_idx[i]) / float(max(1, len(self.paths[i]) - 1))

    # ---------------- Obstacles cache ----------------
    def _refresh_obstacle_xy(self):
        for j in range(self.num_obstacles):
            t, _ = self.scene.get_obstacle_pose(j)
            self._obstacle_xy[j, 0] = float(t[0])
            self._obstacle_xy[j, 1] = float(t[1])

    def _build_dynamic_obstacle_array(self, exclude_agent: int) -> np.ndarray:
        parts: List[np.ndarray] = []
        if self.num_obstacles > 0:
            parts.append(self._obstacle_xy.copy())
        for j in range(self.num_vehicles):
            if j == exclude_agent:
                continue
            xj, yj, _ = self._get_vehicle_pose_xyyaw(j)
            parts.append(np.array([[xj, yj]], dtype=np.float32))
        if len(parts) == 0:
            return np.zeros((0, 2), dtype=np.float32)
        return np.vstack(parts)

    # ---------------- NN helpers ----------------
    def _nearest_obstacle(self, x: float, y: float) -> Tuple[float, float, float]:
        if self.num_obstacles == 0:
            return 0.0, 0.0, 1e6
        diff = self._obstacle_xy - np.array([x, y], dtype=np.float32)
        dists = np.linalg.norm(diff, axis=1)
        idx = int(np.argmin(dists))
        return float(diff[idx, 0]), float(diff[idx, 1]), float(dists[idx])

    def _nearest_vehicle(self, i: int) -> Tuple[float, float, float]:
        xi, yi, _ = self._get_vehicle_pose_xyyaw(i)
        best_dist, best_dx, best_dy = 1e6, 0.0, 0.0
        for j in range(self.num_vehicles):
            if j == i:
                continue
            xj, yj, _ = self._get_vehicle_pose_xyyaw(j)
            dx, dy = xj - xi, yj - yi
            d = math.hypot(dx, dy)
            if d < best_dist:
                best_dist, best_dx, best_dy = d, dx, dy
        return best_dx, best_dy, best_dist

    # ---------------- Obs builders ----------------
    def _build_global_state(self) -> np.ndarray:
        parts = []
        for i in range(self.num_vehicles):
            x, y, yaw = self._get_vehicle_pose_xyyaw(i)
            tx, ty, _ = self._target_xyyaw(i)
            prog = self._progress(i)
            parts.append([x, y, yaw, tx - x, ty - y, prog])
        return np.asarray(parts, dtype=np.float32).reshape(-1)

    def _build_obs(self) -> Dict[str, Dict[str, np.ndarray]]:
        gs = self._build_global_state()
        obs = {}
        for i, aid in enumerate(self.agents):
            x, y, yaw = self._get_vehicle_pose_xyyaw(i)
            tx, ty, tyaw = self._target_xyyaw(i)
            prog = self._progress(i)

            dx_goal = tx - x
            dy_goal = ty - y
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

    # ---------------- Collision ----------------
    def _check_collisions(self) -> np.ndarray:
        cols = np.zeros(self.num_vehicles, dtype=bool)
        positions = np.array(
            [self._get_vehicle_pose_xyyaw(i)[:2] for i in range(self.num_vehicles)],
            dtype=np.float32,
        )
        for i in range(self.num_vehicles):
            for j in range(i + 1, self.num_vehicles):
                if np.linalg.norm(positions[i] - positions[j]) < self.collision_dist:
                    cols[i] = True
                    cols[j] = True
        if self.num_obstacles > 0:
            for i in range(self.num_vehicles):
                diffs = self._obstacle_xy - positions[i]
                dists = np.linalg.norm(diffs, axis=1)
                if np.any(dists < self.collision_dist):
                    cols[i] = True
        return cols

    # ---------------- Replan ----------------
    def _do_replan(self, i: int) -> bool:
        if self._replan_cooldown_counter[i] > 0:
            print(f"[MARL_env] agent_{i} REPLAN blocked by cooldown ({self._replan_cooldown_counter[i]} steps left).")
            return False

        cur_x, cur_y, cur_yaw = self._get_vehicle_pose_xyyaw(i)
        start = (cur_x, cur_y, cur_yaw)
        goal = self._original_goals[i]
        dyn_obs = self._build_dynamic_obstacle_array(exclude_agent=i)

        new_path = hybrid_astar(
            start=start,
            goal=goal,
            occ_map=self.occ_map,
            dynamic_obs_xy=dyn_obs,
            collision_radius=self.collision_dist,
        )
        if new_path is None or len(new_path) < 2:
            print(f"[MARL_env] agent_{i} REPLAN failed -- no path returned.")
            return False

        self.paths[i] = new_path
        self.path_idx[i] = 0
        self.last_progress[i] = 0.0
        self._replan_cooldown_counter[i] = self.replan_cooldown
        print(f"[MARL_env] agent_{i} REPLAN success -- new path has {len(new_path)} waypoints.")
        return True

    # ---------------- Random initial paths ----------------
    def _generate_random_paths(self) -> List[List[Tuple[float, float, float]]]:
        import random
        n = self.num_vehicles
        if len(self.scene.goal_candidates) < n:
            raise RuntimeError(f"Not enough goal candidates ({len(self.scene.goal_candidates)}) for {n} vehicles")

        chosen_goals = random.sample(self.scene.goal_candidates, k=n)

        paths: List[List[Tuple[float, float, float]]] = []
        self._original_goals = []

        print(f"\n[MARL_env] Generating {n} random initial paths with Hybrid A* ...")
        for i in range(n):
            sx, sy, syaw = self._get_vehicle_pose_xyyaw(i)
            gx, gy = chosen_goals[i]["pos"]
            gyaw = math.radians(float(chosen_goals[i]["yaw_deg"]))
            start = (sx, sy, syaw)
            goal = (float(gx), float(gy), float(gyaw))
            self._original_goals.append(goal)

            dyn_obs = self._build_dynamic_obstacle_array(exclude_agent=i)
            print(f"  agent_{i}: start=({sx:.1f},{sy:.1f},{syaw:.2f}rad) -> goal=({gx:.1f},{gy:.1f},{gyaw:.2f}rad)")

            path = hybrid_astar(
                start=start,
                goal=goal,
                occ_map=self.occ_map,
                dynamic_obs_xy=dyn_obs,
                collision_radius=self.collision_dist,
            )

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

    # ---------------- Reset ----------------
    def _reset_impl(self, *, seed=None, options=None):
        super().reset(seed=seed)

        # IMPORTANT: stop physics before teleporting rigid bodies
        if self._timeline is not None:
            try:
                self._timeline.stop()
            except Exception:
                pass

        if not self._spawned:
            print("[MARL_env] >>> 1", flush=True)
            self.scene.load_assets(self.num_vehicles, self.num_obstacles)
            self.scene.setup_vehicle_ops(apply_initial_pose=True)
            self.scene.setup_obstacle_ops(apply_initial_pose=True)
            self.scene.set_initial_camera_view()
            # Optional: force Camera/Headlight mode
            # self.scene.set_camera_light(mode=1, headlight_intensity=5.0)
            self._spawned = True
        else:
            # reset simulation state (safer than only moving rigid bodies while playing)
            try:
                self.sim_ctx.reset()
            except Exception:
                pass
            print("[MARL_env] >>> 2", flush=True)
            self.scene.setup_obstacle_ops(apply_initial_pose=True)
            if self._use_random_paths:
                self.scene.setup_vehicle_ops(apply_initial_pose=True)

        # book-keeping
        self.step_count = 0
        self.path_idx[:] = 0
        self.last_progress[:] = 0.0
        self._goal_reached[:] = False
        self._agent_done[:] = False
        self.prev_action[:] = 0.0
        self._replan_cooldown_counter[:] = 0

        # refresh obstacle cache AFTER teleport
        self._refresh_obstacle_xy()

        # paths
        if self._use_random_paths:
            self.paths = self._generate_random_paths()
            for i in range(self.num_vehicles):
                if self.paths[i] is None or len(self.paths[i]) == 0:
                    raise RuntimeError(f"Empty path for agent_{i} after random generation.")
            for i in range(self.num_vehicles):
                x0, y0, yaw0 = self.paths[i][0]
                self._set_vehicle_pose_xyyaw(i, x0, y0, float(yaw0))
                self.prev_pos[i] = [x0, y0]
        else:
            self.paths = [list(p) for p in self._initial_paths]
            for i in range(self.num_vehicles):
                x0, y0, yaw0 = self.paths[i][0]
                self._set_vehicle_pose_xyyaw(i, x0, y0, float(yaw0))
                self.prev_pos[i] = [x0, y0]

        # restart physics
        if self._timeline is not None:
            try:
                self._timeline.play()
            except Exception:
                pass

        # settle
        for _ in range(5):
            self.sim_ctx.step(render=(not self.headless))

        obs = self._build_obs()
        info = {a: {} for a in self.agents}
        return obs, info

    def reset(self, *, seed=None, options=None):
        print("[MARL_env] >>> reset() entered", flush=True)
        try:
            return self._reset_impl(seed=seed, options=options)
        except Exception:
            print("[MARL_env] !!! reset() exception !!!", flush=True)
            print(traceback.format_exc(), flush=True)
            raise

    # ---------------- Step ----------------
    def step(self, action_dict: Dict[str, int]):
        self.step_count += 1

        for i in range(self.num_vehicles):
            x, y, _ = self._get_vehicle_pose_xyyaw(i)
            self.prev_pos[i] = [x, y]

        for i in range(self.num_vehicles):
            if self._replan_cooldown_counter[i] > 0:
                self._replan_cooldown_counter[i] -= 1

        replan_success = np.zeros(self.num_vehicles, dtype=bool)

        # movement
        for i, aid in enumerate(self.agents):
            print(f"========= agent, {i}, ==========")
            act = int(action_dict.get(aid, FOLLOW))
            self.prev_action[i] = float(act)
            if self._agent_done[i]:
                continue

            if act == REPLAN:
                replan_success[i] = self._do_replan(i)
                print("replan")
                continue
            if act == STOP:
                print("stop")
                continue

            print("follow")
            cur_x, cur_y, cur_yaw = self._get_vehicle_pose_xyyaw(i)
            tgt_x, tgt_y, tgt_yaw = self._target_xyyaw(i)
            print(f"cur states,{i} ,{cur_x}, {cur_y}, {cur_yaw}")
            print(f"tar states, {i} {tgt_x}, {tgt_y}, {tgt_yaw}")

            dx = tgt_x - cur_x
            dy = tgt_y - cur_y
            dist = math.hypot(dx, dy)

            if dist < 1e-6:
                new_idx = int(self.path_idx[i]) + 1
                if new_idx < len(self.paths[i]):
                    self.path_idx[i] = new_idx
                continue

            step_move = dist / max(self.sub_steps, 1)

            for _ in range(self.sub_steps):
                cur_x, cur_y, cur_yaw = self._get_vehicle_pose_xyyaw(i)
                tgt_x, tgt_y, tgt_yaw = self._target_xyyaw(i)

                dx = tgt_x - cur_x
                dy = tgt_y - cur_y
                dist = math.hypot(dx, dy)
                if dist < 1e-6:
                    break

                move = min(step_move, dist)
                new_x = cur_x + (dx / dist) * move
                new_y = cur_y + (dy / dist) * move

                dyaw = wrap_yaw_pi(tgt_yaw - cur_yaw)
                frac = move / dist
                new_yaw = wrap_yaw_pi(cur_yaw + dyaw * frac)

                self._set_vehicle_pose_xyyaw(i, new_x, new_y, new_yaw)
                self.sim_ctx.step(render=(not self.headless))

            cur_x, cur_y, _ = self._get_vehicle_pose_xyyaw(i)
            tgt_x, tgt_y, _ = self._target_xyyaw(i)
            if math.hypot(tgt_x - cur_x, tgt_y - cur_y) < self.waypoint_reach_dist:
                new_idx = int(self.path_idx[i]) + 1
                if new_idx < len(self.paths[i]):
                    self.path_idx[i] = new_idx

        # collision
        collision_flags = self._check_collisions()

        # rewards/dones
        rewards, terminateds, truncateds, infos = {}, {}, {}, {}

        for i, aid in enumerate(self.agents):
            prog = self._progress(i)
            delta_prog = prog - float(self.last_progress[i])
            self.last_progress[i] = prog

            r = 0.0
            r += self.w_progress * delta_prog

            act = int(action_dict.get(aid, FOLLOW))
            if act == STOP:
                r += self.w_stop
            elif act == REPLAN:
                r += self.w_replan

            r += self.w_time

            if collision_flags[i]:
                r += self.w_collision

            at_goal = (int(self.path_idx[i]) >= len(self.paths[i]) - 1)
            if at_goal and not self._goal_reached[i]:
                r += self.w_goal
                self._goal_reached[i] = True

            rewards[aid] = float(r)

            done_collision = bool(collision_flags[i])
            done_goal = bool(at_goal)
            self._agent_done[i] = done_collision or done_goal

            terminateds[aid] = bool(self._agent_done[i])
            truncateds[aid] = bool((self.step_count >= self.max_steps) and (not terminateds[aid]))

            infos[aid] = {
                "progress": prog,
                "collision": done_collision,
                "goal": done_goal,
                "replan_success": bool(replan_success[i]),
            }

        all_done = all(terminateds[a] for a in self.agents)
        terminateds["__all__"] = bool(np.any(collision_flags)) or all_done
        truncateds["__all__"] = (self.step_count >= self.max_steps) and (not terminateds["__all__"])

        obs = self._build_obs()
        if terminateds.get("__all__") or truncateds.get("__all__"):
            print("\n================ EPISODE END ================", flush=True)
            print(f"[dbg] step={self.step_count}", flush=True)
            print(f"[dbg] __all__ terminated={terminateds.get('__all__')} truncated={truncateds.get('__all__')}", flush=True)

            try:
                print(f"[dbg] collision_flags={list(collision_flags)}", flush=True)
            except Exception:
                pass

            for a in self.agents:
                print(
                    f"[dbg] {a}: term={terminateds.get(a)} trunc={truncateds.get(a)} "
                    f"goal={infos[a].get('goal')} collision={infos[a].get('collision')} progress={infos[a].get('progress')} rewards={rewards.get(a)}",
                    flush=True
                )
            print("============================================\n", flush=True)

        return obs, rewards, terminateds, truncateds, infos

    def close(self):
        try:
            self.scene.shutdown_ros()
        except Exception:
            pass
        try:
            self.sim_app.close()
        except Exception:
            pass
