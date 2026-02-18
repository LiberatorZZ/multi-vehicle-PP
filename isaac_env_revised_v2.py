# isaac_env_revised.py
# Key fixes:
# 1) Do NOT rely on UsdGeom.XformOp.TypeQuatRotate (may not exist in some USD builds).
# 2) For RigidBody prims, prefer teleporting via RigidPrimView (PhysX-safe) instead of XformOps.
# 3) Add a default stage light (Distant + Dome) so "Stage light" mode is not black.

from isaacsim import SimulationApp

import math
import threading
import random
from math import radians
from typing import Dict, Tuple, Optional, List

import omni
from isaacsim.core.utils import stage
from isaacsim.core.api import SimulationContext
from pxr import UsdGeom, Gf, UsdLux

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




def _quat_to_quatd(q):
    """Convert Gf.Quatf/Gf.Quatd -> Gf.Quatd."""
    if isinstance(q, Gf.Quatd):
        return q
    if isinstance(q, Gf.Quatf):
        img = q.GetImaginary()
        return Gf.Quatd(float(q.GetReal()), Gf.Vec3d(float(img[0]), float(img[1]), float(img[2])))
    # best effort: assume has GetReal/GetImaginary
    try:
        img = q.GetImaginary()
        return Gf.Quatd(float(q.GetReal()), Gf.Vec3d(float(img[0]), float(img[1]), float(img[2])))
    except Exception:
        return Gf.Quatd(1.0, Gf.Vec3d(0.0, 0.0, 0.0))


def _quat_to_xyzw_f32(q):
    """Convert Gf.Quat* -> (x,y,z,w) float32 list for RigidPrimView."""
    if isinstance(q, Gf.Quatd) or isinstance(q, Gf.Quatf):
        img = q.GetImaginary()
        return [float(img[0]), float(img[1]), float(img[2]), float(q.GetReal())]
    img = q.GetImaginary()
    return [float(img[0]), float(img[1]), float(img[2]), float(q.GetReal())]
def _try_import_rigid_view():
    """
    Isaac Sim namespaces differ across versions.
    We try both common import paths.
    """
    try:
        from isaacsim.core.prims import RigidPrimView  # type: ignore
        return RigidPrimView
    except Exception:
        pass
    try:
        from omni.isaac.core.prims import RigidPrimView  # type: ignore
        return RigidPrimView
    except Exception:
        return None


RigidPrimView = _try_import_rigid_view()


class VehicleScene:
    """
    Scene spawner + handles for moving prims (vehicles/obstacles).

    IMPORTANT:
    - If prims are RigidBody, moving them by directly writing XformOps while the
      simulation is playing can crash / destabilize PhysX.
    - We therefore prefer RigidPrimView teleport APIs.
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
        z_height: float = 1.5,
    ):
        self.app = app
        self.sim_ctx = sim_ctx

        self.map_usd = map_usd
        self.vehicle_usd = vehicle_usd
        self.obstacle_usd = obstacle_usd if obstacle_usd is not None else vehicle_usd
        self.vehicle_pose_topic_prefix = vehicle_pose_topic_prefix
        self.z_height = float(z_height)

        self.vehicle_prim_path_list: List[str] = []
        self.obstacle_prim_path_list: List[str] = []

        # candidates (you can edit freely)
        self.vehicle_spawn_candidates = [
            {"pos": Gf.Vec3d(10.0, 10.0, self.z_height), "yaw_deg": 0.0},
            {"pos": Gf.Vec3d(20.0, 20.0, self.z_height), "yaw_deg": 0.0},
            {"pos": Gf.Vec3d(10.0, 50.0, self.z_height), "yaw_deg": 90.0},
            {"pos": Gf.Vec3d(25.0, 10.0, self.z_height), "yaw_deg": 30.0},
            {"pos": Gf.Vec3d(15.0, 50.0, self.z_height), "yaw_deg": 30.0},
        ]
        self.obstacle_spawn_candidates = [
            {"pos": Gf.Vec3d(42.88, 83.79, self.z_height), "yaw_deg": 30.0},
            {"pos": Gf.Vec3d(19.44, 50.14, self.z_height), "yaw_deg": 30.0},
            {"pos": Gf.Vec3d(93.22, 50.58, self.z_height), "yaw_deg": 30.0},
            {"pos": Gf.Vec3d(70.0, 80.0, self.z_height), "yaw_deg": 30.0},
            {"pos": Gf.Vec3d(90.0, 30.0, self.z_height), "yaw_deg": 30.0},
        ]
        self.goal_candidates = [
            {"pos": (100.0, 15.0), "yaw_deg": 0.0},
            {"pos": (93.22, 83.79), "yaw_deg": 90.0},
            {"pos": (42.88, 62.79), "yaw_deg": 30},
        ]

        # USD stage handle
        self.stage_ctx = None

        # Fallback (Xform ops) — keep for non-rigid prims or ROS updates
        self.vehicle_t_ops: Dict[str, UsdGeom.XformOp] = {}
        self.vehicle_r_ops: Dict[str, UsdGeom.XformOp] = {}
        self.obstacle_t_ops: Dict[str, UsdGeom.XformOp] = {}
        self.obstacle_r_ops: Dict[str, UsdGeom.XformOp] = {}

        # PhysX-safe rigid views (preferred for RigidBody)
        self.vehicle_view = None
        self.obstacle_view = None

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
        stage.add_reference_to_stage(self.map_usd, "/background")

        self.vehicle_prim_path_list.clear()
        self.obstacle_prim_path_list.clear()

        for i in range(vehicle_number):
            prim_path = f"/vehicle_{i}"
            stage.add_reference_to_stage(self.vehicle_usd, prim_path)
            self.vehicle_prim_path_list.append(prim_path)

        for j in range(obstacle_number):
            prim_path = f"/obstacle_{j}"
            stage.add_reference_to_stage(self.obstacle_usd, prim_path)
            self.obstacle_prim_path_list.append(prim_path)

        # let Kit build the prims
        self.app.update()
        self.stage_ctx = omni.usd.get_context().get_stage()

        # create a default light so Stage-light mode isn't black
        self.ensure_default_stage_light()

        # build rigid views (if available)
        self.build_rigid_views()

        # also build XformOp caches as fallback
        self._cache_xform_ops()

    def _cache_xform_ops(self):
        # vehicles
        self.vehicle_t_ops.clear()
        self.vehicle_r_ops.clear()
        for prim_path in self.vehicle_prim_path_list:
            prim = self.stage_ctx.GetPrimAtPath(prim_path)
            if not prim or not prim.IsValid():
                continue
            xformable = UsdGeom.Xformable(prim)
            t_op, r_op = None, None
            for op in xformable.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate and t_op is None:
                    t_op = op
                # IMPORTANT: TypeQuatRotate may not exist in your USD build.
                quat_rotate_type = getattr(UsdGeom.XformOp, "TypeQuatRotate", None)
                if op.GetOpType() == UsdGeom.XformOp.TypeOrient and r_op is None:
                    r_op = op
                elif quat_rotate_type is not None and op.GetOpType() == quat_rotate_type and r_op is None:
                    r_op = op
            if t_op is None:
                t_op = xformable.AddTranslateOp()
            if r_op is None:
                r_op = xformable.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)
            self.vehicle_t_ops[prim_path] = t_op
            self.vehicle_r_ops[prim_path] = r_op

        # obstacles
        self.obstacle_t_ops.clear()
        self.obstacle_r_ops.clear()
        for prim_path in self.obstacle_prim_path_list:
            prim = self.stage_ctx.GetPrimAtPath(prim_path)
            if not prim or not prim.IsValid():
                continue
            xformable = UsdGeom.Xformable(prim)
            t_op, r_op = None, None
            for op in xformable.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate and t_op is None:
                    t_op = op
                quat_rotate_type = getattr(UsdGeom.XformOp, "TypeQuatRotate", None)
                if op.GetOpType() == UsdGeom.XformOp.TypeOrient and r_op is None:
                    r_op = op
                elif quat_rotate_type is not None and op.GetOpType() == quat_rotate_type and r_op is None:
                    r_op = op
            if t_op is None:
                t_op = xformable.AddTranslateOp()
            if r_op is None:
                r_op = xformable.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)
            self.obstacle_t_ops[prim_path] = t_op
            self.obstacle_r_ops[prim_path] = r_op

    def build_rigid_views(self):
        """
        Create/initialize rigid views for teleporting RigidBody prims safely.
        If RigidPrimView is unavailable, this is a no-op (we fall back to XformOps).
        """
        if RigidPrimView is None:
            self.vehicle_view = None
            self.obstacle_view = None
            return

        try:
            self.vehicle_view = RigidPrimView(prim_paths_expr="/vehicle_*", name="vehicle_view")
            self.obstacle_view = RigidPrimView(prim_paths_expr="/obstacle_*", name="obstacle_view")
            # In most versions this is required:
            if hasattr(self.vehicle_view, "initialize"):
                self.vehicle_view.initialize()
            if hasattr(self.obstacle_view, "initialize"):
                self.obstacle_view.initialize()
        except Exception:
            # If view init fails, fall back.
            self.vehicle_view = None
            self.obstacle_view = None

    # ---------------------------
    # Spawning / teleport helpers
    # ---------------------------
    def setup_vehicle_ops(self, apply_initial_pose: bool = True):
        """
        NOTE: name kept for compatibility with your MARL_env.
        This now *teleports* vehicles (rigid-safe) instead of assuming XformOps only.
        """
        n_v = len(self.vehicle_prim_path_list)
        if not apply_initial_pose or n_v == 0:
            return

        n_cand = len(self.vehicle_spawn_candidates)
        if n_v > n_cand:
            raise RuntimeError(f"Not enough vehicle_spawn_candidates ({n_cand}) for vehicles ({n_v}).")
        chosen = random.sample(self.vehicle_spawn_candidates, k=n_v)

        for i, choice in enumerate(chosen):
            pos = choice["pos"]
            quat = yaw_to_quatf(choice["yaw_deg"])
            self.set_vehicle_pose(i, pos, quat)

    def setup_obstacle_ops(self, apply_initial_pose: bool = True):
        n_o = len(self.obstacle_prim_path_list)
        if not apply_initial_pose or n_o == 0:
            return

        n_cand = len(self.obstacle_spawn_candidates)
        if n_o > n_cand:
            raise RuntimeError(f"Not enough obstacle_spawn_candidates ({n_cand}) for obstacles ({n_o}).")
        chosen = random.sample(self.obstacle_spawn_candidates, k=n_o)

        for j, choice in enumerate(chosen):
            pos = choice["pos"]
            quat = yaw_to_quatf(choice["yaw_deg"])
            self.set_obstacle_pose(j, pos, quat)

    def set_vehicle_pose(self, i: int, pos: Gf.Vec3d, quat: Gf.Quatf):
        """
        PhysX-safe teleport:
        - If rigid view available, use it.
        - Else fallback to XformOp.Set.
        """
        if self.vehicle_view is not None and hasattr(self.vehicle_view, "set_world_poses"):
            try:
                import numpy as np
                p = np.array([[float(pos[0]), float(pos[1]), float(pos[2])]], dtype=np.float32)
                # RigidPrimView uses xyzw quaternion in many versions.
                q_xyzw = np.array([_quat_to_xyzw_f32(quat)], dtype=np.float32)
                # Some Isaac/Omni versions expect quaternions as xyzw, others as wxyz.
                # Try xyzw first, then wxyz.
                def _try_set(qarr):
                    try:
                        self.vehicle_view.set_world_poses(p, qarr, indices=[int(i)])
                    except TypeError:
                        self.vehicle_view.set_world_poses(p, qarr)

                try:
                    _try_set(q_xyzw)
                except Exception:
                    q_wxyz = np.array([[float(quat.GetReal()), *q_xyzw[0, :3]]], dtype=np.float32)
                    _try_set(q_wxyz)

                # Clear velocities if supported (prevents PhysX instability across resets)
                zeros = np.zeros_like(p, dtype=np.float32)
                if hasattr(self.vehicle_view, "set_linear_velocities"):
                    try:
                        self.vehicle_view.set_linear_velocities(zeros, indices=[int(i)])
                    except TypeError:
                        self.vehicle_view.set_linear_velocities(zeros)
                if hasattr(self.vehicle_view, "set_angular_velocities"):
                    try:
                        self.vehicle_view.set_angular_velocities(zeros, indices=[int(i)])
                    except TypeError:
                        self.vehicle_view.set_angular_velocities(zeros)
                return
            except Exception:
                pass

        prim_path = self.vehicle_prim_path_list[i]
        if prim_path in self.vehicle_t_ops:
            self.vehicle_t_ops[prim_path].Set(pos)
        if prim_path in self.vehicle_r_ops:
            self.vehicle_r_ops[prim_path].Set(_quat_to_quatd(quat))

    def set_obstacle_pose(self, j: int, pos: Gf.Vec3d, quat: Gf.Quatf):
        if self.obstacle_view is not None and hasattr(self.obstacle_view, "set_world_poses"):
            try:
                import numpy as np
                p = np.array([[float(pos[0]), float(pos[1]), float(pos[2])]], dtype=np.float32)
                img = quat.GetImaginary()
                q = np.array([[float(img[0]), float(img[1]), float(img[2]), float(quat.GetReal())]], dtype=np.float32)
                try:
                    self.obstacle_view.set_world_poses(p, q, indices=[int(j)])
                except TypeError:
                    self.obstacle_view.set_world_poses(p, q)
                return
            except Exception:
                pass

        prim_path = self.obstacle_prim_path_list[j]
        if prim_path in self.obstacle_t_ops:
            self.obstacle_t_ops[prim_path].Set(pos)
        if prim_path in self.obstacle_r_ops:
            self.obstacle_r_ops[prim_path].Set(_quat_to_quatd(quat))

    def get_vehicle_pose(self, i: int) -> Tuple[Gf.Vec3d, Gf.Quatf]:
        if self.vehicle_view is not None and hasattr(self.vehicle_view, "get_world_poses"):
            try:
                pos, quat = self.vehicle_view.get_world_poses()
                # pos: (N,3), quat: (N,4) xyzw
                p = pos[int(i)]
                q = quat[int(i)]
                return (
                    Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])),
                    Gf.Quatf(float(q[3]), Gf.Vec3f(float(q[0]), float(q[1]), float(q[2]))),
                )
            except Exception:
                pass

        prim_path = self.vehicle_prim_path_list[i]
        t = self.vehicle_t_ops[prim_path].Get()
        q = self.vehicle_r_ops[prim_path].Get()
        return t, q

    def get_obstacle_pose(self, j: int) -> Tuple[Gf.Vec3d, Gf.Quatf]:
        if self.obstacle_view is not None and hasattr(self.obstacle_view, "get_world_poses"):
            try:
                pos, quat = self.obstacle_view.get_world_poses()
                p = pos[int(j)]
                q = quat[int(j)]
                return (
                    Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])),
                    Gf.Quatf(float(q[3]), Gf.Vec3f(float(q[0]), float(q[1]), float(q[2]))),
                )
            except Exception:
                pass

        prim_path = self.obstacle_prim_path_list[j]
        t = self.obstacle_t_ops[prim_path].Get()
        q = self.obstacle_r_ops[prim_path].Get()
        return t, q

    # ---------------------------
    # Camera & lighting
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

    def ensure_default_stage_light(self):
        """
        If you use "Stage" lighting mode but the USD has no lights,
        everything looks black. We add a simple DistantLight + DomeLight once.
        """
        try:
            st = self.stage_ctx
            if st is None:
                return

            # If any UsdLux light exists, do nothing
            for prim in st.Traverse():
                if prim and prim.IsValid() and prim.GetTypeName().endswith("Light"):
                    return

            # Create a minimal light rig under /World
            world = st.GetPrimAtPath("/World")
            if not world or not world.IsValid():
                UsdGeom.Xform.Define(st, "/World")

            distant = UsdLux.DistantLight.Define(st, "/World/KeyLight")
            distant.CreateIntensityAttr(5000.0)
            distant.CreateAngleAttr(0.53)

            dome = UsdLux.DomeLight.Define(st, "/World/DomeLight")
            dome.CreateIntensityAttr(1000.0)

            self.app.update()
        except Exception:
            pass

    def set_camera_light(self, mode: int = 1, headlight_intensity: float = 5.0):
        """
        Try to set viewport lighting mode (varies by version).
        mode suggestions:
          0 = Stage, 1 = Camera/Headlight, 2 = Auto (varies)
        """
        import carb
        s = carb.settings.get_settings()

        for k in [
            "/app/viewport/lightingMode",
            "/persistent/app/viewport/lightingMode",
            "/exts/omni.kit.viewport.window/lightingMode",
        ]:
            try:
                s.set_int(k, int(mode))
            except Exception:
                pass

        for k in [
            "/app/viewport/headlightIntensity",
            "/persistent/app/viewport/headlightIntensity",
            "/exts/omni.kit.viewport.window/headlightIntensity",
        ]:
            try:
                s.set_float(k, float(headlight_intensity))
            except Exception:
                pass

    # ---------------------------
    # Optional ROS bridge (kept unchanged)
    # ---------------------------
    def setup_ros_subscriber(self):
        if not ENABLE_ROS:
            return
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

        for idx, prim_path in enumerate(self.vehicle_prim_path_list):
            has_pose, pos, quat = self._pose_node.fetch_pose(prim_path)
            if not has_pose:
                continue
            self.set_vehicle_pose(idx, pos, quat)

    def shutdown_ros(self):
        if not ENABLE_ROS:
            return
        try:
            if self._executor is not None:
                self._executor.shutdown()
            if self._pose_node is not None:
                self._pose_node.destroy_node()
            if self._rclpy_inited:
                import rclpy
                rclpy.shutdown()
        except Exception as e:
            print(f"[VehicleScene] ROS shutdown exception: {e}")
