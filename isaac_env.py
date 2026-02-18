# isaac_env.py  (unchanged — no bugs found here)
from isaacsim import SimulationApp

import math
import time
import threading
import random
from math import radians
from typing import Dict, Tuple, Optional, List

import omni
from isaacsim.core.utils import extensions, stage
from isaacsim.core.api import SimulationContext
from pxr import UsdGeom, Gf

# ROS2 is optional. Only enable extension if you really need it.
ENABLE_ROS = False


def yaw_to_quatf(yaw_deg: float) -> Gf.Quatf:
    """Yaw about +Z in degrees -> Gf.Quatf(w, (x,y,z))"""
    yaw_rad = radians(float(yaw_deg))
    return Gf.Quatf(
        float(math.cos(yaw_rad / 2.0)),
        Gf.Vec3f(0.0, 0.0, float(math.sin(yaw_rad / 2.0))),
    )


def quatf_to_yaw_deg(q: Gf.Quatf) -> float:
    """Extract yaw (deg) from a Gf.Quatf assuming small roll/pitch."""
    imag = q.GetImaginary()
    real = q.GetReal()
    return math.degrees(2.0 * math.atan2(float(imag[2]), float(real)))


class VehicleScene:
    """
    Scene spawner + USD prim handles (translate/orient ops).
    Optional ROS pubs/subs (disabled by default for training).
    """

    def __init__(
        self,
        *,
        app: SimulationApp,
        sim_ctx: SimulationContext,
        map_usd: str,
        vehicle_usd: str,
        obstacle_usd: Optional[str] = None,
        vehicle_pose_topic_prefix: str = "/vehicle_pose",
    ):
        self.app = app
        self.sim_ctx = sim_ctx

        self.map_usd = map_usd
        self.vehicle_usd = vehicle_usd
        self.obstacle_usd = obstacle_usd if obstacle_usd is not None else vehicle_usd

        self.vehicle_pose_topic_prefix = vehicle_pose_topic_prefix

        self.vehicle_prim_path_list: List[str] = []
        self.obstacle_prim_path_list: List[str] = []

        self.vehicle_spawn_candidates = [
            # {"pos": Gf.Vec3d(10.0, 20.0, 1.5), "yaw_deg": 0.0},
            # {"pos": Gf.Vec3d(15.0, 20.0, 1.5), "yaw_deg": 0.0},
            {"pos": Gf.Vec3d(10.0, 50.0, 1.5), "yaw_deg": 90.0},
            # {"pos": Gf.Vec3d(25.0, 10.0, 1.5), "yaw_deg": 30.0},
            {"pos": Gf.Vec3d(30.0, 10.0, 1.5), "yaw_deg": 30.0},
        ]
        self.obstacle_spawn_candidates = [
            {"pos": Gf.Vec3d(42.88, 83.79, 1.5), "yaw_deg": 30.0},
            {"pos": Gf.Vec3d(19.44, 50.14, 1.5), "yaw_deg": 30.0},
            {"pos": Gf.Vec3d(93.22, 50.58, 1.5), "yaw_deg": 30.0},
            {"pos": Gf.Vec3d(70.0, 80.0, 1.5), "yaw_deg": 30.0},
            {"pos": Gf.Vec3d(90.0, 30.0, 1.5), "yaw_deg": 30.0},
        ]

        self.goal_candidates = [
            # {"pos": (42.88, 62.79), "yaw_deg": 30},
            {"pos": (100.0, 15.0), "yaw_deg": 0.0},
            {"pos": (93.22, 83.79), "yaw_deg": 90.0},
        ]

        self.stage_ctx = None

        self.vehicle_t_ops: Dict[str, UsdGeom.XformOp] = {}
        self.vehicle_r_ops: Dict[str, UsdGeom.XformOp] = {}
        self.obstacle_t_ops: Dict[str, UsdGeom.XformOp] = {}
        self.obstacle_r_ops: Dict[str, UsdGeom.XformOp] = {}

        # Optional ROS
        self._rclpy_inited = False
        self._pose_node = None
        self._executor = None
        self._spin_thread = None

        self._pub_node = None
        self._pub_executor = None
        self._pub_thread = None

    # ---------------------------
    # Asset loading / prim spawn
    # ---------------------------
    def load_assets(self, vehicle_number: int, obstacle_number: int):
        # import omni
        # from isaacsim.core.utils import stage
        stage.add_reference_to_stage(self.map_usd, "/background")

        for i in range(vehicle_number):
            prim_path = f"/vehicle_{i}"
            stage.add_reference_to_stage(self.vehicle_usd, prim_path)
            self.vehicle_prim_path_list.append(prim_path)

        for j in range(obstacle_number):
            prim_path = f"/obstacle_{j}"
            stage.add_reference_to_stage(self.obstacle_usd, prim_path)
            self.obstacle_prim_path_list.append(prim_path)

        self.app.update()
        self.stage_ctx = omni.usd.get_context().get_stage()

    # ---------------------------
    # Xform ops setup (vehicles)
    # ---------------------------
    def setup_vehicle_ops(self, apply_initial_pose: bool = True):
        self.vehicle_t_ops.clear()
        self.vehicle_r_ops.clear()

        n_v = len(self.vehicle_prim_path_list)
        if apply_initial_pose:
            n_cand = len(self.vehicle_spawn_candidates)
            if n_v > n_cand:
                raise RuntimeError(
                    f"Not enough vehicle_spawn_candidates ({n_cand}) for vehicles ({n_v})."
                )
            chosen = random.sample(self.vehicle_spawn_candidates, k=n_v)
        else:
            chosen = [None] * n_v

        for prim_path, choice in zip(self.vehicle_prim_path_list, chosen):
            prim = self.stage_ctx.GetPrimAtPath(prim_path)
            if not prim or not prim.IsValid():
                raise RuntimeError(f"Vehicle prim '{prim_path}' not found or invalid.")

            xformable = UsdGeom.Xformable(prim)
            t_op, r_op = None, None
            for op in xformable.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate and t_op is None:
                    t_op = op
                if op.GetOpType() in (UsdGeom.XformOp.TypeOrient, UsdGeom.XformOp.TypeQuatRotate) and r_op is None:
                    r_op = op
            if t_op is None:
                t_op = xformable.AddTranslateOp()
            if r_op is None:
                r_op = xformable.AddOrientOp()

            self.vehicle_t_ops[prim_path] = t_op
            self.vehicle_r_ops[prim_path] = r_op

            if apply_initial_pose and choice is not None:
                t_op.Set(choice["pos"])
                r_op.Set(yaw_to_quatf(choice["yaw_deg"]))

    # ---------------------------
    # Xform ops setup (obstacles)
    # ---------------------------
    def setup_obstacle_ops(self, apply_initial_pose: bool = True):
        self.obstacle_t_ops.clear()
        self.obstacle_r_ops.clear()

        n_o = len(self.obstacle_prim_path_list)
        if apply_initial_pose:
            n_cand = len(self.obstacle_spawn_candidates)
            if n_o > n_cand:
                raise RuntimeError(
                    f"Not enough obstacle_spawn_candidates ({n_cand}) for obstacles ({n_o})."
                )
            chosen = random.sample(self.obstacle_spawn_candidates, k=n_o)
        else:
            chosen = [None] * n_o

        for prim_path, choice in zip(self.obstacle_prim_path_list, chosen):
            prim = self.stage_ctx.GetPrimAtPath(prim_path)
            if not prim or not prim.IsValid():
                raise RuntimeError(f"Obstacle prim '{prim_path}' not found or invalid.")

            xformable = UsdGeom.Xformable(prim)
            t_op, r_op = None, None
            for op in xformable.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate and t_op is None:
                    t_op = op
                if op.GetOpType() in (UsdGeom.XformOp.TypeOrient, UsdGeom.XformOp.TypeQuatRotate) and r_op is None:
                    r_op = op
            if t_op is None:
                t_op = xformable.AddTranslateOp()
            if r_op is None:
                r_op = xformable.AddOrientOp()

            self.obstacle_t_ops[prim_path] = t_op
            self.obstacle_r_ops[prim_path] = r_op

            if apply_initial_pose and choice is not None:
                t_op.Set(choice["pos"])
                r_op.Set(yaw_to_quatf(choice["yaw_deg"]))

    # ---------------------------
    # Camera view
    # ---------------------------
    def set_initial_camera_view(self, eye=(100, 50, 250), target=(100, 50, 0)):
        try:
            if hasattr(self.sim_ctx, "set_camera_view"):
                self.sim_ctx.set_camera_view(eye=list(eye), target=list(target))
                return
        except Exception:
            pass
        try:
            from isaacsim.core.utils.viewports import set_camera_view
            set_camera_view(eye=list(eye), target=list(target))
        except Exception as e:
            print(f"[VehicleScene] Failed to set camera view: {e}")

    def set_camera_light(self):
        import carb
        s = carb.settings.get_settings()
        # 兼容多个版本的 key
        for k in [
            "/app/viewport/lightingMode",
            "/persistent/app/viewport/lightingMode",
            "/exts/omni.kit.viewport.window/lightingMode",
        ]:
            try:
                s.set_int(k, 0)  # 1 通常是 Camera/Headlight（若无效再换 0/2）
                print("light", flush=True)
            except Exception:
                pass

        # 可选：提高 headlight 强度
        for k in [
            "/app/viewport/headlightIntensity",
            "/persistent/app/viewport/headlightIntensity",
            "/exts/omni.kit.viewport.window/headlightIntensity",
        ]:
            
            try:
                s.set_float(k, 5.0)
                
            except Exception:
                pass

    # ---------------------------
    # Optional ROS bridge (pub/sub)
    # ---------------------------
    def setup_ros_subscriber(self):
        if not ENABLE_ROS:
            return
        # from isaacsim.core.utils import extensions
        import rclpy
        from rclpy.node import Node
        from rclpy.executors import SingleThreadedExecutor
        from geometry_msgs.msg import PoseStamped

        if not self.vehicle_prim_path_list:
            print("[VehicleScene] No vehicles spawned; skip ROS subscriber.")
            return

        class MultiVehiclePoseSub(Node):
            def __init__(self, prim_paths, topic_prefix: str):
                super().__init__("multi_vehicle_pose_sub")
                self._lock = threading.Lock()
                self._poses = {}

                for idx, prim_path in enumerate(prim_paths):
                    topic = f"{topic_prefix}_{idx}"
                    self._poses[prim_path] = (
                        False,
                        Gf.Vec3d(0.0, 0.0, 0.0),
                        Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)),
                    )
                    self.create_subscription(PoseStamped, topic, self._make_cb(prim_path), 10)
                    self.get_logger().info(f"Subscribed {topic} -> {prim_path}")

            def _make_cb(self, prim_path: str):
                def _cb(msg: PoseStamped):
                    qx, qy, qz, qw = (
                        float(msg.pose.orientation.x),
                        float(msg.pose.orientation.y),
                        float(msg.pose.orientation.z),
                        float(msg.pose.orientation.w),
                    )
                    pos = Gf.Vec3d(
                        float(msg.pose.position.x),
                        float(msg.pose.position.y),
                        float(msg.pose.position.z),
                    )
                    quat = Gf.Quatf(qw, Gf.Vec3f(qx, qy, qz))
                    with self._lock:
                        self._poses[prim_path] = (True, pos, quat)
                return _cb

            def fetch_pose(self, prim_path: str) -> Tuple[bool, Gf.Vec3d, Gf.Quatf]:
                with self._lock:
                    return self._poses.get(
                        prim_path,
                        (False, Gf.Vec3d(0.0, 0.0, 0.0), Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0))),
                    )

        if not self._rclpy_inited:
            rclpy.init(args=None)
            self._rclpy_inited = True

        self._pose_node = MultiVehiclePoseSub(self.vehicle_prim_path_list, self.vehicle_pose_topic_prefix)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._pose_node)
        self._spin_thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._spin_thread.start()

    def update_vehicle_poses_from_ros(self):
        if not ENABLE_ROS:
            return
        if self._pose_node is None:
            return
        if not self.sim_ctx.is_playing():
            return

        for prim_path in self.vehicle_prim_path_list:
            has_pose, pos, quat = self._pose_node.fetch_pose(prim_path)
            if not has_pose:
                continue
            self.vehicle_t_ops[prim_path].Set(pos)
            self.vehicle_r_ops[prim_path].Set(quat)

    def setup_ros_publishers(self, vehicle_pub_period_s: float = 0.01):
        if not ENABLE_ROS:
            return
        # from isaacsim.core.utils import extensions
        import rclpy
        from rclpy.node import Node
        from rclpy.executors import SingleThreadedExecutor
        from geometry_msgs.msg import PoseStamped

        if not self._rclpy_inited:
            rclpy.init(args=None)
            self._rclpy_inited = True

        class PosePub(Node):
            def __init__(self, parent: "VehicleScene", period_s: float):
                super().__init__("pose_pub")
                self.parent = parent
                self.vehicle_pubs = {}
                self.obstacle_pubs = {}

                for i, prim_path in enumerate(parent.vehicle_prim_path_list):
                    self.vehicle_pubs[prim_path] = self.create_publisher(PoseStamped, f"/sim_vehicle_pose_{i}", 10)

                for j, prim_path in enumerate(parent.obstacle_prim_path_list):
                    self.obstacle_pubs[prim_path] = self.create_publisher(PoseStamped, f"/sim_obstacle_pose_{j}", 10)

                self._pub_obstacles_once()
                self.create_timer(period_s, self._pub_vehicles)

            def _make_msg(self, pos: Gf.Vec3d, quat: Gf.Quatf) -> PoseStamped:
                msg = PoseStamped()
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.pose.position.x = float(pos[0])
                msg.pose.position.y = float(pos[1])
                msg.pose.position.z = float(pos[2])
                msg.pose.orientation.w = float(quat.GetReal())
                img = quat.GetImaginary()
                msg.pose.orientation.x = float(img[0])
                msg.pose.orientation.y = float(img[1])
                msg.pose.orientation.z = float(img[2])
                return msg

            def _pub_obstacles_once(self):
                for prim_path, pub in self.obstacle_pubs.items():
                    t_op = self.parent.obstacle_t_ops.get(prim_path)
                    r_op = self.parent.obstacle_r_ops.get(prim_path)
                    if t_op is None or r_op is None:
                        continue
                    pub.publish(self._make_msg(t_op.Get(), r_op.Get()))
                self.get_logger().info("Published obstacle poses once.")

            def _pub_vehicles(self):
                for prim_path, pub in self.vehicle_pubs.items():
                    t_op = self.parent.vehicle_t_ops.get(prim_path)
                    r_op = self.parent.vehicle_r_ops.get(prim_path)
                    if t_op is None or r_op is None:
                        continue
                    pub.publish(self._make_msg(t_op.Get(), r_op.Get()))

        self._pub_node = PosePub(self, vehicle_pub_period_s)
        self._pub_executor = SingleThreadedExecutor()
        self._pub_executor.add_node(self._pub_node)
        self._pub_thread = threading.Thread(target=self._pub_executor.spin, daemon=True)
        self._pub_thread.start()

    def shutdown_ros(self):
        if not ENABLE_ROS:
            return
        try:
            if self._executor is not None:
                self._executor.shutdown()
            if self._pose_node is not None:
                self._pose_node.destroy_node()
            if self._pub_executor is not None:
                self._pub_executor.shutdown()
            if self._pub_node is not None:
                self._pub_node.destroy_node()
            if self._rclpy_inited:
                import rclpy
                rclpy.shutdown()
        except Exception as e:
            print(f"[VehicleScene] ROS shutdown exception: {e}")
