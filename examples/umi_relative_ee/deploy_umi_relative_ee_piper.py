#!/usr/bin/env python

r"""    
Deploy ACT policy trained with UMI-style processor pipeline on Piper 6-DOF arm.

Uses synchronous control (no subprocess), same pattern as deploy_relative_ee_processor_so101.py.
The preprocessor/postprocessor handle all rot6d ↔ aa conversions automatically.

Hardware:
  - Piper arm via CAN bus (piper_sdk)
  - Gripper: built-in (via PiperInterface) or external DM4310 (via serial)
  - Camera via LeRobot camera abstraction (intelrealsense or opencv)

Usage:
    python deploy_umi_relative_ee_piper.py \
        --pretrained_path outputs/.../pretrained_model \
        --can_port can0 \
        --gripper_port /dev/ttyACM0 \
        --gripper_type external \
        --cameras "{camera: {type: intelrealsense, serial_number_or_name: '230322274337', fps: 30, width: 640, height: 480}}" \
        --warm_start

    # Hand-held USB camera, no robot: inference + trajectory overlay only.
    # The USB 1600x1200 frame is converted to the D405 640x480 view.
    python deploy_umi_relative_ee_piper.py \
        --pretrained_path outputs/.../pretrained_model \
        --dry_run --usb_camera --device cuda --num_steps 300
"""

import argparse
import glob
import importlib.util
import logging
import os
import queue
import re
import subprocess
import sys
import threading
import time
import queue as py_queue
import threading
from contextlib import contextmanager
from enum import Enum, auto

import cv2
import numpy as np
import torch
import yaml

from lerobot.cameras import CameraConfig

# Ensure RealSenseCameraConfig is importable for parse_cameras_config
from lerobot.cameras.opencv import OpenCVCamera
from lerobot.cameras.opencv.configuration_opencv import Cv2Backends, OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.configs.policies import PreTrainedConfig
from lerobot.model.kinematics import RobotKinematics
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.processor import RobotProcessorPipeline, to_umi_absolute_actions, umi_chain_kind
from lerobot.processor.converters import (
    robot_action_observation_to_transition,
    transition_to_robot_action,
)
from lerobot.robots.so_follower.robot_kinematic_processor import (
    EEBoundsAndSafety,
    InverseKinematicsEEToJoints,
)
from lerobot.utils.constants import OBS_STATE

try:
    from examples.umi_relative_ee.control_logger import ControlLogger, make_control_logger
except ModuleNotFoundError:
    # Supports direct execution from inside examples/umi_relative_ee.
    from control_logger import ControlLogger, make_control_logger  # type: ignore[no-redef]

logger = logging.getLogger(__name__)

ARM_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]

HOME_POSE_DEG = np.array([0.0, 50.60, -50.40, -1.21, 10.00, 0.00])
SAFE_POSE_DEG = np.array([0.0, -2.08, 1.8, 1.35, 17.16, 0.0])
START_POSE_DEG = np.array([0.0, 79.2, -31.3, 0.0,   -45.85, 0.0])

# External DM4310 gripper (MIT mode, radians) — physical range of THIS rig
# (2026-10-09 calibration): 0 rad = fully open, +0.95 rad = fully closed.
GRIPPER_OPEN_RAD = 0.0
GRIPPER_CLOSED_RAD = 0.95

# Built-in Piper gripper (mm) — typical range
GRIPPER_OPEN_MM = 0.0
GRIPPER_CLOSED_MM = 55.0

DEFAULT_URDF_PATH = os.path.normpath(os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "sroi-piper",
    "src", "utils", "piper_urdf", "piper_sroiv2.urdf",
)))
DEFAULT_PIPER_SRC_PATH = os.path.normpath(os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "sroi-piper", "src",
)))
DEFAULT_DEPLOY_FRAME = "camera_link"


@contextmanager
def _timed_phase(name: str):
    """Time a startup phase and log the elapsed time in ms."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        print(f"[startup] {name}: {(time.perf_counter() - t0) * 1000:.0f} ms")


# ---------------------------------------------------------------------------
# Non-blocking keyboard input (pynput.Listener + queue)
# ---------------------------------------------------------------------------

# Recognized key names — normalized to lowercase single chars or special tokens.
_KEY_MAP = {
    "q": "q", "r": "r", "s": "s", ".": "dot", "h": "h",
    "space": "space", "esc": "esc",
}


_KEYMAP_HELP = """
╔══════════════════════════════════════════════════════════════╗
║                    KEYBOARD CONTROLS                         ║
║       (policy inference always runs; these keys              ║
║        only control whether the arm executes it)             ║
╠══════════════════════════════════════════════════════════════╣
║  s          engage control — arm starts following policy     ║
║  SPACE      pause control — arm holds pose, overlay live     ║
║  q          move to START pose, then pause control           ║
║  r          move to SAFE pose, then pause control            ║
║  . (period) execute one chunk (~30 actions) then re-pause    ║
║  h          reprint this keymap                              ║
║  ESC        graceful shutdown (cleanup + safe pose)          ║
║  Ctrl+C     force quit (same cleanup)                        ║
╚══════════════════════════════════════════════════════════════╝
""".strip()


class KeyboardCommandHandler:
    """后台线程式非阻塞键盘读取器。

    工作模型(生产者-消费者):
      后台  pynput.Listener 是一个 daemon 线程, 钩住操作系统的全局键盘事件——
            任何按键(哪怕焦点不在本程序任何窗口)都会触发 _on_press 回调;
      识别  _normalize 只认 _KEY_MAP 里的 7 个键(q/r/s/./h/space/esc),
            其余按键直接丢弃——随手敲键盘不会污染命令队列;
      缓冲  认出的键名放入 queue.Queue(线程安全 FIFO, 自带跨线程锁),
            生产者 = 监听线程, 消费者 = 控制主循环;
      消费  主循环每拍 poll() 非阻塞取一个(微秒级, 不拖慢 30Hz 循环);
            drain() 一次取空(长阻塞动作后清掉期间积压的按键)。

    为什么用后台线程而不是读 stdin: 终端/OpenCV 窗口没有焦点时照样能收到
    按键; pynput 本来就是 LeRobot 依赖(teleoperators/keyboard 在用)。
    支持 with 上下文: __enter__ 启动监听, __exit__ 自动停止。
    """

    def __init__(self) -> None:
        self._queue: queue.Queue[str] = queue.Queue()   # 跨线程命令队列(线程自带锁)
        self._listener = None
        self._lock = threading.Lock()

    def connect(self) -> None:
        from pynput import keyboard as pk
        self._listener = pk.Listener(on_press=self._on_press)   # 每次按键进回调一次
        self._listener.daemon = True   # daemon 线程: 主进程退出时自动跟着死
        self._listener.start()

    def disconnect(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None

    def __enter__(self) -> "KeyboardCommandHandler":
        self.connect()
        return self

    def __exit__(self, *exc) -> None:
        self.disconnect()

    def _on_press(self, key) -> None:
        # 监听线程侧回调: 每按一个键进这里一次(全局钩子, 与窗口焦点无关)
        name = self._normalize(key)
        if name is not None:           # 认识的键才入队, 其余静默丢弃
            self._queue.put(name)

    @staticmethod
    def _normalize(key) -> str | None:
        # pynput 传来的按键对象有两种: KeyCode(可打印字符, 有 .char 属性)
        # 和 Key(特殊键如 space/esc, 有 .name 属性)。统一小写后查 _KEY_MAP
        # 归一成命令名("dot"/"space"/"esc"...); 不认识的键返回 None(丢弃)。
        if hasattr(key, "char"):
            ch = (key.char or "").lower()
            return _KEY_MAP.get(ch)
        if hasattr(key, "name"):
            return _KEY_MAP.get(key.name.lower())
        return None

    def poll(self) -> str | None:
        """Return the next queued key name, or None if empty. Non-blocking."""
        # 主循环每拍调用: 非阻塞取队首; 队空(Empty 异常)返回 None → 本拍无按键
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    def drain(self) -> list[str]:
        """Pop all pending keys (useful after a long blocking move)."""
        # 循环 poll 直到取空: q/r 的阻塞移位(2-3s)期间积压的按键在这里一次清掉
        out = []
        while True:
            k = self.poll()
            if k is None:
                break
            out.append(k)
        return out


class LoopState(Enum):
    PAUSED = auto()
    INFERENCE = auto()
    MOVING = auto()
    SHUTDOWN = auto()


def gripper_norm_to_external(gripper_norm: float, kp: float, kd: float) -> tuple:
    # Dataset/policy convention is 1.0=open, 0.0=closed (verified 2026-10-09:
    # episode starts ~0.996 in open-approach, ends ~0.05 grasped), the OPPOSITE
    # of what the old mapping assumed. This rig: 0 rad=open, +0.95=closed, so
    # close(0) -> +0.95 and open(1) -> 0.
    pos = (1.0 - gripper_norm) * (GRIPPER_CLOSED_RAD - GRIPPER_OPEN_RAD) + GRIPPER_OPEN_RAD
    return kp, kd, pos


def gripper_norm_to_builtin(gripper_norm: float) -> float:
    return gripper_norm * (GRIPPER_CLOSED_MM - GRIPPER_OPEN_MM) + GRIPPER_OPEN_MM


def gripper_external_to_norm(pos_rad: float) -> float:
    # Feedback direction must match the dataset too: physical open (0 rad) is
    # norm 1.0, physical closed (+0.95) is norm 0.0.
    return 1.0 - (pos_rad - GRIPPER_OPEN_RAD) / (GRIPPER_CLOSED_RAD - GRIPPER_OPEN_RAD)


def gripper_builtin_to_norm(pos_mm: float) -> float:
    return (pos_mm - GRIPPER_OPEN_MM) / (GRIPPER_CLOSED_MM - GRIPPER_OPEN_MM)


def endEffector_pose_axisAngle_from_fk(kinematics, joints_deg: np.ndarray, gripper_norm: float) -> np.ndarray:
    """当前 EE 位姿(7D): [x,y,z(基座系), wx,wy,wz(轴角旋转向量), gripper_norm]。"""
    endEffector_pose_4x4 = kinematics.forward_kinematics(joints_deg)
    pos = endEffector_pose_4x4[:3, 3]
    from scipy.spatial.transform import Rotation
    rotvec = Rotation.from_matrix(endEffector_pose_4x4[:3, :3]).as_rotvec()
    return np.concatenate([pos, rotvec, [gripper_norm]]).astype(np.float32)


def move_to_pose(piper, gripper, target_deg, *, label, gripper_kp=0.0, gripper_kd=0.0,
                 duration=3.0, open_gripper=True):
    """Move arm to an absolute joint pose (degrees) and (optionally) open the gripper.

    Sends the target to the Piper and lets its internal controller smooth the
    trajectory; sleeps `duration` s to let it arrive. Blocks the caller — by
    design, the inference loop is paused during this.
    """
    logger.info(f"Moving to {label} pose: {target_deg}")
    piper.write_joints(target_deg)
    if gripper is not None and open_gripper:
        gripper.send_command(kp=gripper_kp, kd=gripper_kd, position=0.0)
    time.sleep(duration)


def move_to_safe(piper, gripper, gripper_kp, gripper_kd, duration=3.0):
    """Move arm to safe pose and open gripper before disable."""
    move_to_pose(
        piper, gripper, SAFE_POSE_DEG,
        label="safe", gripper_kp=gripper_kp, gripper_kd=gripper_kd,
        duration=duration, open_gripper=True,
    )


def resync_ik_safety(ik_pipeline, kinematics, piper):
    """Re-anchor the IK safety check to the arm's real pose after a direct move.

    q/r move the arm via piper.write_joints(), which bypasses ik_pipeline — so
    EEBoundsAndSafety._last_pos stays at the last *pre-move* target. Without
    resyncing, the first action after re-engaging (s) is measured against that
    stale pose and rejected as an "EE jump > 0.05m". Set _last_pos to the current
    EE so the next action is compared to where the arm actually is.
    """
    current_joints = piper.read_joints()
    endEffector_pose_4x4 = kinematics.forward_kinematics(current_joints)
    endEffector_pos = endEffector_pose_4x4[:3, 3].copy()
    for step in ik_pipeline.steps:
        if hasattr(step, "_last_pos"):
            step._last_pos = endEffector_pos
    logger.info(f"Resynced IK safety _last_pos to current EE pos: {np.round(endEffector_pos, 3)}")


# ---------------------------------------------------------------------------
# Visualization helpers (from visualize_predictions.py)
# ---------------------------------------------------------------------------

def get_kinematic_transforms(urdf_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Return T_opt_cam (optical→cam) and T_cam_ee (cam→ee) at the neutral pose.

    These are static transforms between fixed links, so we use placo's RobotWrapper
    directly for FK — no KinematicsSolver (that's IK-only machinery). The flags skip
    collision-pair setup and visual-mesh parsing, avoiding the slow self-collision
    scan (~15 s on the Piper URDF) and stderr warning spam from the previous
    3x RobotKinematics approach.
    """
    import placo
    flags = placo.Flags.ignore_collisions | placo.Flags.collision_as_visual
    robot = placo.RobotWrapper(str(urdf_path), flags)
    robot.update_kinematics()
    T_opt_cam = np.asarray(robot.get_T_a_b("camera_optical_link", "camera_link"))
    T_cam_ee = np.asarray(robot.get_T_a_b("camera_link", "ee_link"))
    return T_opt_cam, T_cam_ee


def rot6d_to_matrix(action_10d: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = action_10d[:3]
    a1, a2 = action_10d[3:6], action_10d[6:9]
    b1 = a1 / np.linalg.norm(a1)
    b2 = a2 - np.dot(b1, a2) * b1
    b2 = b2 / np.linalg.norm(b2)
    b3 = np.cross(b1, b2)
    T[:3, :3] = np.stack([b1, b2, b3])
    return T


def _axisAngle_to_4x4(action_7d: np.ndarray) -> np.ndarray:
    """7D 绝对动作 (xyz + rotvec) → 4x4 位姿（基座系）。"""
    T = np.eye(4)
    R, _ = cv2.Rodrigues(np.asarray(action_7d[3:6], dtype=np.float64))
    T[:3, :3] = R
    T[:3, 3] = np.asarray(action_7d[:3], dtype=np.float64)
    return T


def relative_actions_to_3d_points(
    T_rel_list: list[np.ndarray], T_opt_cam: np.ndarray, T_cam_ee: np.ndarray,
) -> np.ndarray:
    positions = [(T_opt_cam @ T_cam_ee)[:3, 3].copy()]
    for T_rel in T_rel_list:
        pos = (T_opt_cam @ T_rel @ T_cam_ee)[:3, 3]
        positions.append(pos.copy())
    return np.array(positions)


def project_points_to_image(points_3d: np.ndarray, K: np.ndarray) -> np.ndarray:
    z = points_3d[:, 2:3]
    z = np.where(np.abs(z) < 1e-6, 1e-6, z)
    pts = (K @ points_3d.T).T
    return pts[:, :2] / z


def draw_trajectory_on_image(
    img: np.ndarray, points_2d: np.ndarray, gripper: np.ndarray | None = None,
) -> np.ndarray:
    img_draw = img.copy()
    n = len(points_2d)
    if n == 0:
        return img_draw
    colors = [
        (int(255 * i / max(1, n - 1)), int(255 * (1 - i / max(1, n - 1))), 0)
        for i in range(max(1, n - 1))
    ]
    h, w = img.shape[:2]
    for i in range(len(points_2d) - 1):
        pt1 = tuple(points_2d[i].astype(int))
        pt2 = tuple(points_2d[i + 1].astype(int))
        if 0 <= pt1[0] < w and 0 <= pt1[1] < h and 0 <= pt2[0] < w and 0 <= pt2[1] < h:
            cv2.line(img_draw, pt1, pt2, colors[i % len(colors)], 2)
            if gripper is not None and i < len(gripper) and gripper[i] < 0.1:
                cv2.drawMarker(img_draw, pt1, (255, 0, 0), cv2.MARKER_CROSS, markerSize=6, thickness=2)
    for pt, col in [(points_2d[0], (0, 255, 0)), (points_2d[-1], (0, 0, 255))]:
        p = tuple(pt.astype(int))
        if 0 <= p[0] < w and 0 <= p[1] < h:
            cv2.circle(img_draw, p, 5, col, -1)
    return img_draw


def extract_action_stats(preprocessor) -> dict:
    for step in preprocessor.steps:
        if hasattr(step, "stats") and step.stats and "action" in step.stats:
            return step.stats["action"]
    raise ValueError("No action stats found in preprocessor")


def unnormalize_actions(tensor: torch.Tensor, stats: dict) -> torch.Tensor:
    min_val = torch.as_tensor(stats["min"], device=tensor.device, dtype=tensor.dtype)
    max_val = torch.as_tensor(stats["max"], device=tensor.device, dtype=tensor.dtype)
    return tensor * (max_val - min_val) / 2 + (max_val + min_val) / 2


def auto_detect_realsense_serial() -> str | None:
    try:
        import pyrealsense2 as rs
        ctx = rs.context()
        devices = ctx.query_devices()
        if len(devices) > 0:
            return devices[0].get_info(rs.camera_info.serial_number)
    except Exception:
        pass
    return None


def parse_cameras_config(cameras_str: str | None) -> dict[str, CameraConfig]:
    if not cameras_str or cameras_str.strip() == "":
        return {}
    cameras_dict = yaml.safe_load(cameras_str)
    if not isinstance(cameras_dict, dict):
        raise ValueError(f"Expected dict, got {type(cameras_dict)}")
    cameras: dict[str, CameraConfig] = {}
    for name, config in cameras_dict.items():
        camera_type = config.pop("type", None)
        if camera_type is None:
            raise ValueError(f"Camera '{name}' missing 'type' field")
        if camera_type == "intelrealsense" and "serial_number_or_name" not in config:
            serial = auto_detect_realsense_serial()
            if serial:
                config["serial_number_or_name"] = serial
                logger.info(f"Auto-detected RealSense serial: {serial}")
            else:
                raise ValueError("No RealSense device found and no serial_number_or_name provided")
        camera_config_class = CameraConfig.get_choice_class(camera_type)
        cameras[name] = camera_config_class(**config)
    return cameras


# ---------------------------------------------------------------------------
# USB (DECXIN) camera -> D405 view
#
# The USB image is remapped to the D405 640x480 pixel grid by the validated
# converter written for this rig.  It is loaded from the cheap-camera
# experiment folder so there is a single source of truth for the calibration.
# Geometry only: no color correction is applied.
# ---------------------------------------------------------------------------
D405_VIEW_SCRIPT = os.environ.get(
    "SROI_D405_VIEW_SCRIPT",
    os.path.expanduser("~/部署便宜相机实验/scripts/转换到D405视角.py"),
)
USB_CAMERA_KEY = "camera"  # must match observation.images.camera in the checkpoint

_D405_VIEW_CACHE = None


def _load_d405_view_module():
    """Load the validated D405-view converter module (cached)."""
    global _D405_VIEW_CACHE
    if _D405_VIEW_CACHE is None:
        if not os.path.exists(D405_VIEW_SCRIPT):
            raise FileNotFoundError(
                f"D405 view converter not found: {D405_VIEW_SCRIPT}\n"
                "Set SROI_D405_VIEW_SCRIPT to the path of 转换到D405视角.py."
            )
        spec = importlib.util.spec_from_file_location("sroi_d405_view", D405_VIEW_SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _D405_VIEW_CACHE = module
    return _D405_VIEW_CACHE


def _v4l2_text(dev: str, *args: str) -> str:
    try:
        return subprocess.run(
            ["v4l2-ctl", "-d", dev, *args],
            capture_output=True, text=True, timeout=5,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _supports_1600x1200_mjpg(dev: str) -> bool:
    txt = _v4l2_text(dev, "--list-formats-ext")
    return "1600x1200" in txt and "MJPG" in txt


def find_usb_camera(explicit: str | None = None) -> str:
    """Find the DECXIN V4L2 capture node (1600x1200 MJPG). Nodes renumber on replug."""
    if explicit and explicit != "auto":
        if not os.path.exists(explicit):
            raise FileNotFoundError(
                f"{explicit} does not exist; run `v4l2-ctl --list-devices`"
            )
        return explicit

    candidates = sorted(
        glob.glob("/dev/video*"),
        key=lambda p: int(re.sub(r"\D", "", p) or 0),
    )
    # The UVC metadata node exposes no capture formats, so the capability check
    # also filters it out.
    for dev in candidates:
        if "DECXIN" in _v4l2_text(dev, "-D").upper() and _supports_1600x1200_mjpg(dev):
            return dev
    for dev in candidates:
        if _supports_1600x1200_mjpg(dev):
            logger.warning("DECXIN not found by name; using first 1600x1200 MJPG node: %s", dev)
            return dev

    raise RuntimeError(
        "No 1600x1200 MJPG V4L2 camera found. Run:\n"
        "  v4l2-ctl --list-devices\n"
        "  v4l2-ctl --list-formats-ext -d /dev/videoN"
    )


class D405ViewCamera(OpenCVCamera):
    """OpenCVCamera that outputs the D405 640x480 view (one geometric remap).

    Overrides only the post-processing hook, which runs in the camera's
    background read thread after LeRobot has validated the raw 1600x1200 frame
    and converted BGR -> RGB.  read/async_read/read_latest/warmup are inherited.
    """

    def __init__(self, config: OpenCVCameraConfig, converter):
        super().__init__(config)
        self._converter = converter

    def _postprocess_image(self, image):
        rgb = super()._postprocess_image(image)
        return self._converter(rgb)  # (480, 640, 3) RGB

    def connect(self, warmup: bool = True) -> None:
        super().connect(warmup=warmup)
        # Public size attributes describe the frames consumers receive.
        self.width, self.height = self._converter.out_size

    def __str__(self):
        return f"D405ViewCamera({self.index_or_path})"


def build_usb_camera(device: str | None = None):
    """Build (but do not connect) the USB camera converted to the D405 view."""
    module = _load_d405_view_module()
    dev = find_usb_camera(device)
    config = OpenCVCameraConfig(
        index_or_path=str(dev),  # cv2 rejects pathlib.Path here
        fps=30,
        width=1600,
        height=1200,
        fourcc="MJPG",           # YUYV cannot sustain 30 fps at this resolution
        backend=Cv2Backends.V4L2,
        warmup_s=2,
    )
    logger.info(
        "USB camera: %s 1600x1200 MJPG @ 30 fps -> D405 view 640x480 (K405 fx=%.3f)",
        dev, module.K405[0, 0],
    )
    return D405ViewCamera(config, module.Converter((1600, 1200)))


def build_cameras(args):
    """Build either the existing RealSense/OpenCV set or the converted USB camera."""
    if args.usb_camera is not None:
        if args.cameras:
            raise ValueError("--cameras and --usb_camera are mutually exclusive.")
        return {USB_CAMERA_KEY: build_usb_camera(args.usb_camera)}
    cameras_config = parse_cameras_config(args.cameras)
    if not cameras_config:
        raise ValueError("No cameras configured. Use --cameras or --usb_camera.")
    return make_cameras_from_configs(cameras_config)


def resolve_camera_matrix(args, camera_matrix):
    """The converted USB view already lives on the D405 pixel grid."""
    if camera_matrix is None and args.usb_camera is not None:
        K405 = _load_d405_view_module().K405
        logger.info(
            "USB camera mode: using D405 intrinsics for trajectory overlay (fx=%.3f)",
            K405[0, 0],
        )
        return K405.copy()
    return camera_matrix


class ChunkPrefetcher:
    """s 连续模式的异步预取推理器。

    控制线程在队列剩余 ≤ fire_threshold 时把观测快照丢给后台线程,自己继续
    走心跳;结果用 generation 计数做时效校验——任何暂停/清队事件都会使在途
    结果作废(与"恢复执行以实测位姿重新锚定"的安全原则一致)。
    """

    def __init__(self, worker_fn):
        self._req_q: py_queue.Queue = py_queue.Queue(maxsize=1)
        self._out_q: py_queue.Queue = py_queue.Queue()
        self._stop = threading.Event()
        self._generation = 0
        self._thread = threading.Thread(
            target=worker_fn, args=(self._stop, self._req_q, self._out_q), daemon=True
        )
        self._thread.start()

    @property
    def generation(self) -> int:
        return self._generation

    def dispatch(self, batch, dispatch_tick: int, ee_anchor) -> int | None:
        """提交一份观测快照;已有请求在途时返回 None(不重复派发)。"""
        if self._req_q.empty():
            self._generation += 1
            self._req_q.put((self._generation, dispatch_tick, batch, ee_anchor))
            return self._generation
        return None

    def poll(self):
        """非阻塞收取一份完成结果 (gen, dispatch_tick, actions, infer_ms) 或 None。"""
        try:
            return self._out_q.get_nowait()
        except py_queue.Empty:
            return None

    def invalidate(self) -> None:
        """使在途/已到结果全部作废(暂停、清队、模式切换时调用)。"""
        self._generation += 1
        while True:
            try:
                self._out_q.get_nowait()
            except py_queue.Empty:
                break

    def stop(self) -> None:
        self._stop.set()
        try:
            self._req_q.put_nowait(None)
        except py_queue.Full:
            pass


def load_policy_and_processors(model_path: str, device: torch.device):
    """Load any supported policy and its checkpointed relative-EE processors.

    Also classifies the checkpoint's UMI convention: "ee_pair" checkpoints
    (new chain) want a two-frame observation.ee pair per tick and restore
    absolute actions in this loop; "action_derived" checkpoints (legacy chain)
    want a single live pose as observation.state and rely on the postprocessor's
    cache to restore absolute actions.
    """
    policy_config = PreTrainedConfig.from_pretrained(model_path)
    policy_class = get_policy_class(policy_config.type)
    policy = policy_class.from_pretrained(model_path, local_files_only=True)
    policy.eval()
    policy.config.device = str(device)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=model_path,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    return policy, preprocessor, postprocessor, umi_chain_kind(model_path)


def add_policy_task(batch: dict, policy, task: str | None) -> None:
    if policy.name not in ("smolvla", "pi05"):
        return
    if not task:
        raise ValueError(
            f"{policy.name} deployment requires --task (for this dataset: 'pick the strawberry')."
        )
    # The pi05/SmolVLA prompt tokenizers read `task` from complementary data as
    # a sequence of strings; a bare string would be iterated char-by-char.
    batch["task"] = [task]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Deploy UMI-style relative EE policy on Piper arm"
    )
    parser.add_argument("--pretrained_path", type=str, required=True)
    parser.add_argument("--task", type=str, default=None, help="Language task required by SmolVLA")
    parser.add_argument("--can_port", type=str, default="can0")
    parser.add_argument("--gripper_port", type=str, default="/dev/ttyACM0")
    parser.add_argument(
        "--gripper_type",
        type=str,
        default="external",
        choices=["external"],
        help="external (DM4310 serial) — builtin Piper gripper path removed (不使用原厂夹爪)",
    )
    parser.add_argument("--cameras", type=str, default=None,
                        help='YAML camera config. serial_number_or_name auto-detected if omitted. e.g. "{camera: {type: intelrealsense, fps: 30, width: 640, height: 480}}"')
    parser.add_argument(
        "--usb_camera", nargs="?", const="auto", default=None, metavar="DEVICE",
        help="Use the DECXIN USB camera, converted to the D405 640x480 view. "
             "Bare flag auto-detects the 1600x1200 MJPG node; pass /dev/videoN to force. "
             "Mutually exclusive with --cameras.",
    )
    parser.add_argument("--urdf_path", type=str, default=DEFAULT_URDF_PATH)
    parser.add_argument("--deploy_frame", type=str, default=DEFAULT_DEPLOY_FRAME)
    parser.add_argument("--n_action_steps", type=int, default=30)
    parser.add_argument(
        "--prefetch_threshold", type=int, default=10,
        help="s 连续模式(仅 ee_pair 链): 队列剩余步数 ≤ 该值时向推理线程派发预取。"
             "需 ≥ 推理时延拍数 + 融合窗口,否则融合窗口自动缩短。",
    )
    parser.add_argument(
        "--blend_window", type=int, default=6,
        help="新块到达后,与旧队列重叠融合的固定步数(线性斜坡,旧→新),之后全用新动作。",
    )
    parser.add_argument(
        "--sync_infer", action="store_true",
        help="禁用异步预取,推理回到队列空时的同步路径(旧行为)。",
    )
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--warm_start", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no_vis", action="store_true",
                        help="Disable camera + trajectory visualization")
    parser.add_argument("--num_steps", type=int, default=0)
    parser.add_argument("--ee_bounds_min", type=float, nargs=3, default=[-0.5, -0.5, -0.1])
    parser.add_argument("--ee_bounds_max", type=float, nargs=3, default=[0.5, 0.5, 0.6])
    parser.add_argument("--max_ee_step_m", type=float, default=0.05)
    parser.add_argument("--gripper_kp", type=float, default=5.0)
    parser.add_argument("--gripper_kd", type=float, default=0.5)
    parser.add_argument("--dry_run", action="store_true",
                        help="No arm/gripper — camera + inference + trajectory overlay only")
    parser.add_argument("--camera_info_path", type=str, default=None,
                        help="camera_info.json for intrinsics (dry_run trajectory projection)")
    parser.add_argument("--initial_state", type=float, nargs=7, default=None,
                        help="Initial 7D aa state [x,y,z,wx,wy,wz,gripper] for dry_run")
    parser.add_argument("--update_state", action="store_true",
                        help="Chain predictions: last predicted action becomes next state (dry_run)")
    parser.add_argument(
        "--log", nargs="?", default=None, const="",
        help="Log every control tick for offline analysis. Off by default. "
             "Bare '--log' writes to logs/sync_<timestamp>.csv (+ .json meta); "
             "'--log PATH' uses PATH as the stem (suffixes added automatically).",
    )
    return parser.parse_args()


def run_dry_run(args):
    """Camera-only mode: inference + trajectory overlay, no arm/gripper."""
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Load policy + processors
    logger.info(f"Loading policy from: {args.pretrained_path}")
    policy, preprocessor, postprocessor, chain_kind = load_policy_and_processors(
        args.pretrained_path, device
    )
    logger.info("UMI chain kind: %s", chain_kind)
    logger.info("Policy and processors loaded")

    action_stats = extract_action_stats(preprocessor)

    # Kinematic transforms for projection
    T_opt_cam, T_cam_ee = get_kinematic_transforms(args.urdf_path)

    # Camera intrinsics
    camera_matrix = None
    if args.camera_info_path:
        import json
        with open(args.camera_info_path) as f:
            info = json.load(f)
        K_flat = info["K"]
        camera_matrix = np.array(K_flat, dtype=np.float64).reshape(3, 3)
        logger.info(f"Loaded camera matrix: fx={camera_matrix[0,0]:.1f}")

    # Connect camera
    cameras = build_cameras(args)
    for cam_name, camera in cameras.items():
        camera.connect()
        logger.info(f"Camera connected: {cam_name}")
    camera_matrix = resolve_camera_matrix(args, camera_matrix)

    # Auto-detect RealSense intrinsics if not provided
    if camera_matrix is None:
        try:
            import pyrealsense2 as rs
            for cam in cameras.values():
                if hasattr(cam, "rs_pipeline") and cam.rs_pipeline is not None:
                    profile = cam.rs_pipeline.get_active_profile()
                    intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
                    camera_matrix = np.array([
                        [intrinsics.fx, 0, intrinsics.ppx],
                        [0, intrinsics.fy, intrinsics.ppy],
                        [0, 0, 1],
                    ])
                    logger.info(f"Auto-detected RealSense intrinsics: fx={intrinsics.fx:.1f}")
                    break
        except Exception:
            pass

    if camera_matrix is None and not args.no_vis:
        logger.warning("No camera intrinsics — trajectory overlay disabled")

    # Identity state (no robot)
    current_state = np.array(
        args.initial_state if args.initial_state else [0, 0, 0, 0, 0, 0, 0.5],
        dtype=np.float32,
    )
    # ee 链路(ee_pair)用: 上一拍的合成 state,构造 (t-1, t) 观测对。
    prev_state: np.ndarray | None = None

    policy.reset()
    preprocessor.reset()
    postprocessor.reset()

    step_count = 0
    logger.info("Starting dry-run loop (Ctrl+C to stop)")

    try:
        while args.num_steps == 0 or step_count < args.num_steps:
            t0 = time.perf_counter()

            if chain_kind == "ee_pair":
                pair = current_state if prev_state is None else prev_state
                endEffector_pose_pair_axisAngle = np.stack([pair, current_state]).astype(np.float32)
                batch = {"observation.ee": torch.from_numpy(endEffector_pose_pair_axisAngle).unsqueeze(0).to(device)}
                prev_state = current_state.copy()
            else:
                state_tensor = torch.from_numpy(current_state).unsqueeze(0).to(device)
                batch = {OBS_STATE: state_tensor}
            add_policy_task(batch, policy, args.task)

            for cam_name, camera in cameras.items():
                img = camera.read()
                img_float = img.astype(np.float32) / 255.0
                img_chw = np.transpose(img_float, (2, 0, 1))
                batch[f"observation.images.{cam_name}"] = (
                    torch.from_numpy(img_chw).unsqueeze(0).to(device)
                )

            with torch.no_grad():
                processed = preprocessor(batch)
                pred_10d = policy.predict_action_chunk(processed)

            # Unnormalize to get relative rot6d actions
            actions_rel = unnormalize_actions(pred_10d, action_stats).cpu().numpy()
            actions_rel = actions_rel[0] if actions_rel.ndim == 3 else actions_rel

            # Chain state if requested
            if args.update_state:
                from scipy.spatial.transform import Rotation
                prev_state = current_state.copy()
                T_ref = np.eye(4)
                T_ref[:3, :3] = Rotation.from_rotvec(current_state[3:6]).as_matrix()
                T_ref[:3, 3] = current_state[:3]
                T_rel_last = rot6d_to_matrix(actions_rel[-1])
                T_abs_last = T_ref @ T_rel_last
                current_state = np.concatenate([
                    T_abs_last[:3, 3],
                    Rotation.from_matrix(T_abs_last[:3, :3]).as_rotvec(),
                    [actions_rel[-1, 9]],
                ]).astype(np.float32)

            # Project trajectory
            if not args.no_vis:
                T_rel_list = [rot6d_to_matrix(a) for a in actions_rel]
                traj_3d = relative_actions_to_3d_points(T_rel_list, T_opt_cam, T_cam_ee)

                for cam_name in cameras:
                    cam_img = batch[f"observation.images.{cam_name}"].cpu().numpy()
                    cam_img = np.transpose(cam_img[0], (1, 2, 0))
                    cam_img = (cam_img * 255).astype(np.uint8)
                    img_bgr = cv2.cvtColor(cam_img, cv2.COLOR_RGB2BGR)

                    if camera_matrix is not None:
                        pts_2d = project_points_to_image(traj_3d, camera_matrix)
                        img_bgr = draw_trajectory_on_image(img_bgr, pts_2d)

                    cv2.imshow(f"DRY RUN: {cam_name}", img_bgr)

            elapsed = time.perf_counter() - t0
            fps_actual = 1.0 / max(elapsed, 1e-6)
            if step_count % 10 == 0:
                logger.info(f"Step {step_count}: {elapsed*1000:.0f}ms ({fps_actual:.0f} fps)")
            step_count += 1

            key = cv2.waitKey(1) if not args.no_vis else 0
            if key == 27:
                break

    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        for cam_name, camera in cameras.items():
            try:
                camera.disconnect()
            except Exception:
                pass
        logger.info(f"Dry-run done after {step_count} steps")


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, force=True)

    if args.dry_run:
        run_dry_run(args)
        return

    # Import Piper hardware interfaces
    if DEFAULT_PIPER_SRC_PATH not in sys.path:
        sys.path.insert(0, DEFAULT_PIPER_SRC_PATH)

    from modules.piper_interface import PiperInterface

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # ── 1. Load policy + processors ────────────────────────────────────
    model_path = args.pretrained_path
    logger.info(f"Loading policy from: {model_path}")

    with _timed_phase("load policy + processors"):
        policy, preprocessor, postprocessor, chain_kind = load_policy_and_processors(model_path, device)
    logger.info("Policy and processors loaded")

    # s 连续模式的异步预取(仅新链 ee_pair;旧链缓存语义依赖每拍同步调用,保持原路径)。
    prefetcher = None
    if chain_kind == "ee_pair" and not args.sync_infer:
        def _infer_worker(stop_event, req_q, out_q):
            while True:
                req = req_q.get()
                if req is None:
                    return
                gen, dispatch_tick, batch, ee_anchor = req
                t0 = time.perf_counter()
                try:
                    with torch.no_grad():
                        processed = preprocessor(batch)
                        pred_norm = policy.predict_action_chunk(processed)
                        pred = postprocessor(pred_norm)
                    if isinstance(pred, dict) and "action" in pred:
                        pred = pred["action"]
                    # 新链: 以派发拍的实测 ee 为基准还原绝对 7D(与同步路径同一约定)。
                    pred = to_umi_absolute_actions(
                        pred.to(torch.float32),
                        torch.from_numpy(ee_anchor).unsqueeze(0).to(pred.device),
                    )
                    out_q.put((gen, dispatch_tick, pred[0].cpu().numpy(),
                               pred_norm[0].detach().cpu().numpy(),
                               (time.perf_counter() - t0) * 1000.0))
                except Exception as e:  # 推理失败: 交还控制线程走旧块/原地保持
                    logger.warning(f"async inference failed: {e}")
                    out_q.put((gen, dispatch_tick, None, None,
                               (time.perf_counter() - t0) * 1000.0))

        prefetcher = ChunkPrefetcher(_infer_worker)
        logger.info(
            "Async prefetch inference engaged (fire at ≤%d remaining, blend window %d)",
            args.prefetch_threshold, args.blend_window,
        )


    # Visualization setup (shared by both modes)
    with _timed_phase("extract action stats"):
        action_stats = extract_action_stats(preprocessor) if not args.no_vis else None
    viz_T_opt_cam = viz_T_cam_ee = camera_matrix = None
    if not args.no_vis:
        with _timed_phase("load kinematic transforms (URDF)"):
            viz_T_opt_cam, viz_T_cam_ee = get_kinematic_transforms(args.urdf_path)
        if args.camera_info_path:
            import json
            with open(args.camera_info_path) as f:
                info = json.load(f)
            camera_matrix = np.array(info["K"], dtype=np.float64).reshape(3, 3)
        # Try auto-detect from RealSense later after camera connect

    # ── 2. Initialize kinematics ───────────────────────────────────────
    with _timed_phase("init IK kinematics"):
        kinematics = RobotKinematics(
            urdf_path=args.urdf_path,
            target_frame_name=args.deploy_frame,
            joint_names=ARM_JOINTS,
        )
    logger.info(f"URDF: {args.urdf_path}, frame: {args.deploy_frame}")

    # ── 3. Build IK pipeline (7D aa absolute → 6 joint positions) ──────
    ik_pipeline = RobotProcessorPipeline(
        steps=[
            EEBoundsAndSafety(
                end_effector_bounds={"min": args.ee_bounds_min, "max": args.ee_bounds_max},
                max_ee_step_m=args.max_ee_step_m,
            ),
            InverseKinematicsEEToJoints(
                kinematics=kinematics,
                motor_names=ARM_JOINTS,
                initial_guess_current_joints=True,
            ),
        ],
        to_transition=robot_action_observation_to_transition,
        to_output=transition_to_robot_action,
    )

    # ── 4. Connect Piper arm ───────────────────────────────────────────
    logger.info(f"Connecting Piper arm on {args.can_port}")
    piper = PiperInterface(can_port=args.can_port)
    piper.connect()
    logger.info("Piper arm connected")

    # ── 5. Connect gripper (before any movement) ──────────────────────
    gripper = None
    if args.gripper_type == "external":
        from modules.gripper import Gripper

        logger.info(f"Connecting DM4310 gripper on {args.gripper_port}")
        gripper = Gripper(port=args.gripper_port)
        try:
            gripper.connect()
            gripper.send_command(kp=args.gripper_kp, kd=args.gripper_kd, position=0.0)
            logger.info("External gripper connected (position=0, open)")
        except Exception as e:
            logger.error(f"Gripper connection failed: {e}")
            piper.disconnect()
            logger.info("Arm disabled (gripper required but failed)")
            return
    else:
        logger.info("Using built-in Piper gripper")

    # Move to safe pose then start pose
    move_to_safe(piper, gripper, args.gripper_kp, args.gripper_kd, duration=2.0)

    logger.info(f"Moving to start pose: {START_POSE_DEG}")
    piper.write_joints(START_POSE_DEG)
    if gripper is not None:
        gripper.send_command(kp=args.gripper_kp, kd=args.gripper_kd, position=0.0)
    time.sleep(2.0)

    # ── 6. Connect cameras ─────────────────────────────────────────────
    cameras = build_cameras(args)
    for cam_name, camera in cameras.items():
        camera.connect()
        logger.info(f"Camera connected: {cam_name}")
    camera_matrix = resolve_camera_matrix(args, camera_matrix)

    # 可视化相机: 8e 的投影数学(内参 K + 腕部安装外参 + 末端重锚)按单路腕部相机
    # 设计, 只取第一路; 多配的相机仍进观测 batch, 只是不显示。
    viz_cam_name = next(iter(cameras))
    if len(cameras) > 1:
        logger.warning(
            "检测到 %d 路相机: 可视化/轨迹叠加仅用第一路 %s",
            len(cameras), viz_cam_name,
        )

    # Auto-detect RealSense intrinsics if needed
    if not args.no_vis and camera_matrix is None:
        try:
            import pyrealsense2 as rs
            for cam in cameras.values():
                if hasattr(cam, "rs_pipeline") and cam.rs_pipeline is not None:
                    profile = cam.rs_pipeline.get_active_profile()
                    intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
                    camera_matrix = np.array([
                        [intrinsics.fx, 0, intrinsics.ppx],
                        [0, intrinsics.fy, intrinsics.ppy],
                        [0, 0, 1],
                    ])
                    logger.info(f"Auto-detected RealSense intrinsics: fx={intrinsics.fx:.1f}")
                    break
        except Exception:
            pass
        if camera_matrix is None:
            logger.warning("No camera intrinsics — trajectory overlay disabled")

    # ── 7. Warm start ──────────────────────────────────────────────────
    if args.warm_start:
        logger.info(f"Moving to home pose: {HOME_POSE_DEG}")
        piper.write_joints(HOME_POSE_DEG)
        if gripper is not None:
            gripper.send_command(kp=args.gripper_kp, kd=args.gripper_kd, position=0.0)
        time.sleep(3.0)
        # Flush camera frames
        for cam_name, camera in cameras.items():
            camera.read()

    # Reset processors
    policy.reset()
    preprocessor.reset()
    postprocessor.reset()

    # ── 8. Main control loop ───────────────────────────────────────────
    step_count = 0
    ctrl_log: ControlLogger | None = None
    action_queue = []
    # UMI relative-EE chunk provenance for the --log (anchor + raw relative per chunk).
    chunk_id = 0
    chunk_ref_endEffector_pose_axisAngle = None       # 7D EE pose that anchored the current chunk (T_anchor)
    chunk_rel_rot6d = None          # raw per-step relative model output [T, D] for the current chunk
    chunk_rel_offset = 0      # queue[j] ↔ 新块第 chunk_rel_offset+j 行(融合/去头替换后偏移 executed; 同步填充为 0)
    # ee 链路(ee_pair)用: 上一控制拍的 EE 位姿,构造 (t-1, t) 观测对;
    # 首拍 None → 用当前位姿自配对(零速,与训练头样本约定一致)。
    prev_endEffector_pose_axisAngle: np.ndarray | None = None

    logger.info(f"Starting control loop at {args.fps} Hz")
    print(_KEYMAP_HELP)

    ctrl_log = make_control_logger(args, prefix="sync")
    if ctrl_log is not None:
        ctrl_log.start()
    tick = 0

    def log_tick() -> None:
        """Record one control tick to the --log (no-op when logging is off).

        Reads the per-tick `diag` dict + loop locals; called at the end of BOTH
        the PAUSED and INFERENCE branches so every tick is logged.
        """
        if ctrl_log is None:
            return
        if state == LoopState.PAUSED:
            # Sync takes an action every tick (PAUSED 也取, 但 plan_idx 不推进) yet
            # never runs IK while paused → label distinctly from real skips.
            diag["skip_reason"] = "paused"
        elif not diag["popped"]:
            diag["skip_reason"] = "underrun"
        ctrl_log.log(
            step=step_count,
            tick=tick,
            tick_dt_ms=(time.perf_counter() - t0) * 1000.0,
            state=state.name,
            queue=len(action_queue),
            plan_idx=plan_idx,
            left=left,
            e2e_ms=None, wire_ms=None, server_ms=None,
            **diag,
        )

    try:
        with KeyboardCommandHandler() as kb:
            state = LoopState.PAUSED
            single_chunk = False
            plan_idx = 1              # 本拍要执行的队列元素(1 基): 取 action_queue[plan_idx-1]——
                                      # 仅真实执行(IK 成功写入电机)后 +1, 未执行下拍仍取同一个
            left = 0                  # 纯倒计时: 新队列整体替换时赋值为新队列长度, 此后每拍-1
                                      # (暂停也减), 只驱动预取触发——与队列剩余长度解耦
            action_queue_endEffector_pose_4x4_list = None      # 队列各位姿的显示位姿序列(基座系 4x4)——每次队列替换时随队列整条重建,
                                                                # 与 action_queue 逐下标对应; 叠加常显
            plan_idx_at_dispatch = 1
            dispatch_anchor_pose_axisAngle = None  # 异步预取: 派发拍锚定的实测 ee(结果还原与叠层用)
            logger.info("Loop state: PAUSED (press s to engage control)")

            while args.num_steps == 0 or step_count < args.num_steps:
                t0 = time.perf_counter()
                tick += 1
                diag = {
                    "popped": False, "ik_ok": False, "skip_reason": "no_action",
                    "action_timestep": None, "action_ee": None, "ik_joints_rad": None,
                    "current_ee": None, "current_joints_rad": None,
                    "ee_delta_m": None, "joint_delta_max_rad": None, "gripper": None,
                    "work_ms": None,
                    "chunk_id": None, "chunk_ref_ee": None,
                    "action_rel": None,
                }

                # ── 8a. Drain keyboard queue ────────────────────────────
                # 把这一拍之前积压的所有按键按按下顺序处理一遍(while 到队空)
                # 键只控制"臂执不执行"——推理永远在跑; 带 state 门(s 只在暂停时有效等)
                # 防止非法状态切换; 后处理的键可以覆盖先处理键造成的状态。

                # 非阻塞取第一个积压键; 队空为 None, 整段跳过
                key = kb.poll()
                # 存在按键事件的时候会进入循环，循环会把所有挤压的按键全部处理完，后按的会覆盖先按的                  
                while key is not None:
                    
                    if key == "esc":
                        state = LoopState.SHUTDOWN   # 退出主循环(下方 SHUTDOWN 检查处 break)
                        if prefetcher is not None:
                            prefetcher.stop()        # 连后台预取线程一起停
                        logger.info("ESC — graceful shutdown")
                        break                        # 结束本拍按键处理
                    
                    elif key == "q":
                        # q: 阻塞式回 START 位(move_to_pose 内部 sleep 2s), 期间臂不归循环管
                        logger.info("q — moving to START pose (control paused)")
                        move_to_pose(
                            piper, gripper, START_POSE_DEG,
                            label="start",
                            gripper_kp=args.gripper_kp, gripper_kd=args.gripper_kd,
                            duration=2.0, open_gripper=True,
                        )
                        resync_ik_safety(ik_pipeline, kinematics, piper)
                        # 大幅移位后把 IK 求解器的安全起点重同步到实际关节——
                        # 否则下一拍 IK 会从移位前的旧状态出发, 第一解可能跳变
                        action_queue.clear()         # 以下四件套 = 旧计划整体作废:
                        left = 0                     #   触发倒计时清零(悬停立即重新派发)
                        plan_idx = 1                 #   游标回队首
                        action_queue_endEffector_pose_4x4_list = None   # 叠加轨迹消失
                        if prefetcher is not None:
                            prefetcher.invalidate()  # 代数+1: 在途预取结果回来也不认(旧观测预测的)
                        state = LoopState.PAUSED
                        kb.drain()                   # 清掉移位期间积压的按键, 避免回位后误触发
                    
                    elif key == "r":
                        # r: 与 q 完全同构, 只是目标换成 SAFE 位(3s)
                        logger.info("r — moving to SAFE pose (control paused)")
                        move_to_pose(
                            piper, gripper, SAFE_POSE_DEG,
                            label="safe",
                            gripper_kp=args.gripper_kp, gripper_kd=args.gripper_kd,
                            duration=3.0, open_gripper=True,
                        )
                        resync_ik_safety(ik_pipeline, kinematics, piper)
                        action_queue.clear()
                        left = 0
                        plan_idx = 1
                        action_queue_endEffector_pose_4x4_list = None
                        if prefetcher is not None:
                            prefetcher.invalidate()
                        state = LoopState.PAUSED
                        kb.drain()

                    # s：连续执行
                    # 状态门: 仅 PAUSED 有效(INFERENCE 下按 s 无效)
                    elif key == "s" and state == LoopState.PAUSED:

                        action_queue.clear()         # 旧队列作废, 第一块以实测位姿重新锚定
                        left = 0                     # 倒计时清零 → 本拍立即触发首次派发
                        plan_idx = 1
                        action_queue_endEffector_pose_4x4_list = None
                        if prefetcher is not None:
                            prefetcher.invalidate()
                        state = LoopState.INFERENCE  # 下一拍起进入执行分支(8g)
                        logger.info("s — control engaged (arm follows policy)")
                    
                    # 空格：暂停执行, 推理照跑——队列保留不删, 叠加常显
                    # 状态门: 仅 INFERENCE 有效
                    elif key == "space" and state == LoopState.INFERENCE:
                        # 不 invalidate: 臂没有跳变, 在途结果锚定的位姿≈悬停位姿,
                        # 到货照常融合/覆盖队列 = 一次立即的悬停刷新(那次推理不白算)
                        state = LoopState.PAUSED
                        logger.info("space — control paused (arm holds pose, inference still runs)")
                    
                    elif key == "dot" and state == LoopState.PAUSED:
                        # .: 单块试跑——走同步推理路径(8d 的 else 分支), 执行完一块自动回暂停
                        action_queue.clear()
                        single_chunk = True          # 收尾处(8g 后)检测队尾并自动清零回 PAUSED
                        if prefetcher is not None:
                            prefetcher.invalidate()
                        state = LoopState.INFERENCE
                        logger.info(". — execute one chunk then re-pause")
                    
                    elif key == "h":
                        print(_KEYMAP_HELP) # 纯打印帮助, 不改任何状态
                    
                    # 处理下一个积压键，如果队空则会在while条件检测的时候退出循环
                    key = kb.poll()                  

                if state == LoopState.SHUTDOWN:
                    break

                # left 每拍 -1(任何状态,含 PAUSED 与等块拍): 它只是重规划触发的倒计时,
                # 不等于队列剩余长度——队列不删减,执行进度由 plan_idx 表达。
                left -= 1

                # ── 8b. Read sensors (always — feedback during pause too) ─
                current_joints = piper.read_joints()

                if gripper is not None:
                    grip_pos_rad = gripper.position
                    gripper_norm = gripper_external_to_norm(grip_pos_rad)
                else:
                    # 不使用原厂夹爪: 无外置夹爪时(连接失败回退) FK/观测开度取 0.0
                    gripper_norm = 0.0
                gripper_norm = np.clip(gripper_norm, 0.0, 1.0)

                current_endEffector_pose_axisAngle = endEffector_pose_axisAngle_from_fk(kinematics, current_joints, gripper_norm)
                diag["current_ee"] = current_endEffector_pose_axisAngle
                diag["current_joints_rad"] = current_joints
                if chain_kind == "ee_pair":
                    # 新链: 喂 (t-1, t) 两帧 ee 对;首拍自配对 = 零速。
                    # 注意自己带批维 [1,2,7](AddBatch 只处理 1D state/3D 图像)。
                    pair = current_endEffector_pose_axisAngle if prev_endEffector_pose_axisAngle is None else prev_endEffector_pose_axisAngle
                    endEffector_pose_pair_axisAngle = np.stack([pair, current_endEffector_pose_axisAngle]).astype(np.float32)
                    batch = {"observation.ee": torch.from_numpy(endEffector_pose_pair_axisAngle).unsqueeze(0).to(device)}
                    prev_endEffector_pose_axisAngle = current_endEffector_pose_axisAngle.copy()
                else:
                    state_tensor = torch.from_numpy(current_endEffector_pose_axisAngle).unsqueeze(0).to(device)
                    batch = {OBS_STATE: state_tensor}
                add_policy_task(batch, policy, args.task)

                # ── 8c. Read cameras into batch (viz deferred until 8e) ──
                for cam_name, camera in cameras.items():
                    img = camera.read()  # (H, W, 3) RGB uint8
                    img_float = img.astype(np.float32) / 255.0
                    img_chw = np.transpose(img_float, (2, 0, 1))
                    batch[f"observation.images.{cam_name}"] = (
                        torch.from_numpy(img_chw).unsqueeze(0).to(device)
                    )

                # ── 推理调度 ──
                # 异步模式(ee_pair 链 + 未 --sync_infer): 所有推理走后台线程。
                #   s 连续: 队列剩余 ≤ --prefetch_threshold 时预取,结果按
                #           --blend_window 步线性斜坡融合(旧→新),之后纯新块;
                #   悬停:   队列空时照常经线程推理,维持叠层低频刷新。
                # 同步模式(旧链 / single_chunk `.` / --sync_infer): 原路径,
                # 队列空时现场推理(每拍 retain 同帧相对状态的原语义不变)。
                use_async = prefetcher is not None and not single_chunk
                if use_async:
                    result = prefetcher.poll()
                    if result is not None:
                        gen, dispatch_tick, action_chunk_pose_axisAngle, chunk_rel_rot6d, infer_ms = result
                        if gen == prefetcher.generation and action_chunk_pose_axisAngle is not None:
                            # 融合对齐锚 = 派发以来真正写入电机的步数(executed)。
                            # 队列不删减 → 旧侧从当前应执行位取:
                            #   action_queue[plan_idx-1 : plan_idx-1+6] ⊕ 返回值去掉
                            #   executed 个之后的 [0:6]; 融合结果整条替换旧队列。
                            # PAUSED 悬停无真实执行(executed=0): 旧队剩余锚定在旧预测,
                            # 与锚定在当前位姿的新块不可融合 → 整条替换。
                            executed = max(plan_idx - plan_idx_at_dispatch, 0)
                            remaining_old = len(action_queue) - (plan_idx - 1)
                            # 融合窗: 无真实执行(悬停,executed=0)或旧队已空时 overlap=0
                            # → 循环空转,退化为整条替换——不需要单独的 else 分支
                            overlap = min(remaining_old, args.blend_window) if executed > 0 else 0
                            blended = []
                            for i in range(overlap):
                                w_old = (overlap - i) / (overlap + 1)
                                old_t = np.asarray(action_queue[plan_idx - 1 + i], dtype=float)
                                new_t = np.asarray(action_chunk_pose_axisAngle[executed + i], dtype=float)
                                blended.append(w_old * old_t + (1.0 - w_old) * new_t)
                                if ctrl_log is not None:
                                    ctrl_log.log_merge(
                                        step=step_count, tick=tick,
                                        timestep=tick + 1 + i, chunk_id=chunk_id + 1,
                                        weight=1.0 - w_old,
                                        existing_abs=old_t, incoming_abs=new_t,
                                        aggregated_abs=blended[-1], ref_ee=current_endEffector_pose_axisAngle,
                                    )
                            action_queue = blended + list(
                                action_chunk_pose_axisAngle[executed + overlap:args.n_action_steps]
                            )
                            chunk_id += 1
                            chunk_ref_endEffector_pose_axisAngle = (
                                dispatch_anchor_pose_axisAngle.copy() if dispatch_anchor_pose_axisAngle is not None else current_endEffector_pose_axisAngle.copy()
                            )
                            action_queue_endEffector_pose_4x4_list = [_axisAngle_to_4x4(a) @ viz_T_cam_ee for a in action_queue]
                            plan_idx = 1
                            left = len(action_queue)
                            chunk_rel_rot6d = np.asarray(chunk_rel_rot6d) if chunk_rel_rot6d is not None else None
                            chunk_rel_offset = executed
                            logger.info(
                                "async chunk %d: infer %.0f ms, skipped %d, blended %d, queued %d",
                                chunk_id, infer_ms, skipped, overlap, len(action_queue),
                            )
                    # 预取触发: 纯倒计时 left ≤ 阈值(暂停也每拍-1),
                    # 悬停时维持 ~0.7s 一轮的重推理刷新(叠加常显)。
                    if (not single_chunk
                            and left <= args.prefetch_threshold):
                        if prefetcher.dispatch(batch, tick, current_endEffector_pose_axisAngle.copy()) is not None:
                            dispatch_anchor_pose_axisAngle = current_endEffector_pose_axisAngle.copy()
                            plan_idx_at_dispatch = plan_idx
                else:
                    with torch.no_grad():
                        processed = preprocessor(batch)

                    if plan_idx - 1 >= len(action_queue):  # 队列不删减: 游标越过队尾才需要新块
                        with torch.no_grad():
                            pred_norm = policy.predict_action_chunk(processed)

                            pred = postprocessor(pred_norm)

                        if isinstance(pred, dict) and "action" in pred:
                            pred = pred["action"]

                        if chain_kind == "ee_pair":
                            # 新链 post 只做 unnormalize,输出相对 10D chunk;
                            # 以当前实测 ee 为基准还原绝对 7D(取代旧链的后处理缓存)。
                            pred = to_umi_absolute_actions(
                                pred.to(torch.float32),
                                torch.from_numpy(current_endEffector_pose_axisAngle).unsqueeze(0).to(pred.device),
                            )

                        action_chunk_pose_axisAngle = pred[0].cpu().numpy()
                        if step_count < 5:
                            logger.info(f"  Postprocessor output shape: {pred.shape}, dtype: {pred.dtype}")
                            logger.info(f"  First chunk action: {action_chunk_pose_axisAngle[0]}")
                            logger.info(f"  Last chunk action:  {action_chunk_pose_axisAngle[-1]}")
                        action_queue = [
                            action_chunk_pose_axisAngle[i]
                            for i in range(min(args.n_action_steps, len(action_chunk_pose_axisAngle)))
                        ]
                        # UMI chunk provenance for the --log: this chunk is anchored at the
                        # current EE pose (current_endEffector_pose_axisAngle), and chunk_rel_rot6d is its raw relative model
                        # output [T, D] (pred_norm, before the postprocessor made it absolute).
                        chunk_id += 1
                        chunk_ref_endEffector_pose_axisAngle = current_endEffector_pose_axisAngle.copy()
                        action_queue_endEffector_pose_4x4_list = [_axisAngle_to_4x4(a) @ viz_T_cam_ee for a in action_queue]
                        plan_idx = 1
                        left = len(action_queue)
                        chunk_rel_rot6d = pred_norm[0].detach().cpu().numpy()
                        chunk_rel_offset = 0
                        logger.info(f"Predicted chunk of {len(action_queue)} actions")


                # 队列不删减: 本拍动作按 plan_idx(1 基)取 action_queue[plan_idx-1];
                # 没有真实执行(暂停/IK失败)时 plan_idx 不前进, 下拍仍取同一个动作——不丢。
                # 异步模式下等预取结果时游标可能已越过队尾: 该拍不执行、不写电机, 手臂保持当前目标(与 PAUSED 同样的保持语义),等块到了继续。
                if use_async and plan_idx - 1 >= len(action_queue):
                    action_pose_axisAngle = None
                    diag["popped"] = False
                    diag["skip_reason"] = "await_chunk"
                else:
                    action_pose_axisAngle = action_queue[plan_idx - 1]
                    diag["popped"] = True
                diag["action_ee"] = action_pose_axisAngle
                diag["chunk_id"] = chunk_id 
                diag["chunk_ref_ee"] = chunk_ref_endEffector_pose_axisAngle

                # 此处写日志的“action_rel”字段，当前要执行的动作，对应原始输出中的那个相对动作是什么，记录这个数
                # 个人认为这个记录没有任何用，可能是之前的人让AI一股脑全部记录下来的
                if action_pose_axisAngle is not None:
                    # 如果当前拍有可以被执行的目标动作（这个动作一定是通过标准的路径计算出来的）
                    # 队列位置 j 持有的动作，是新到的动作块的第 chunk_rel_offset+j 个动作
                    # 其中 j = plan_idx + 1，chunk_rel_offset = executed = 新块被请求拍和新块收到拍的差值
                    # 此处计算下标并取值
                    rel_row = chunk_rel_offset + (plan_idx - 1)
                    diag["action_rel"] = chunk_rel_rot6d[rel_row]

                # ── 8e. Render viz with the freshly-computed overlay ─────
                # 可视化: 显示当前相机画面, 并把"剩余计划轨迹"投影到图上
                # 单相机设计: 投影数学只对一路腕部相机成立, 直接用启动时定好的 viz_cam_name
                if not args.no_vis: # 命令行 --no_vis 无头模式, 整段跳过
                    cam_name = viz_cam_name
                    # 取 8c 存入 batch 的原始帧: [1,C,H,W] float 0-1 RGB
                    cam_img = batch[f"observation.images.{cam_name}"].cpu().numpy()
                    cam_img = np.transpose(cam_img[0], (1, 2, 0))    # 去批维, CHW → HWC
                    cam_img = (cam_img * 255).astype(np.uint8)       # [0,1] 浮点 → 0-255 整数
                    img_bgr = cv2.cvtColor(cam_img, cv2.COLOR_RGB2BGR)  # torch 帧是 RGB, cv2 要 BGR

                    # camera_matrix = 相机内参 K(3x3), 拿不到则无法投影, 叠加禁用;
                    # action_queue_endEffector_pose_4x4_list = 当前维护的目标动作队列
                    # 需要这俩都存在才能做轨迹投影
                    if camera_matrix is not None and action_queue_endEffector_pose_4x4_list is not None:

                        # 计算当前相机位姿（矩阵形式）（准确来说应该是末段执行器位姿，但是在我们的链路中，末端执行器位姿就是相机位姿）
                        # current_endEffector_pose_axisAngle 已在 8b 由 FK 算好
                        current_endEffector_pose_4x4 = _axisAngle_to_4x4(current_endEffector_pose_axisAngle)

                        # 计算一个 M 用于后续的计算
                        M = viz_T_opt_cam @ np.linalg.inv(current_endEffector_pose_4x4)
                        # 把"记录于替换时刻"的计划位姿搬进以当前实测末端为原点的坐标系;
                        # 再乘 viz_T_opt_cam(固定安装变换, URDF 读入) 转入相机光学系, 供内参投影。
                        first = plan_idx - 1
                        # 画剩余计划: 队列不删减, plan_idx-1(0 基)之前的是已执行 past, 不画;
                        # PAUSED 冻结 plan_idx → 路径冻结常显; 整块执行完 plan_idx 重置 1 → 全程重显。
                        pts3 = np.array([(M @ T)[:3, 3] for T in action_queue_endEffector_pose_4x4_list[first:]])
                        # 逐个计划位姿: 4x4 复合后取平移分量 → 该计划点在相机光学系下的 3D 坐标
                        if len(pts3): # 游标越过队尾时切片为空, 该拍不画(短暂空白)
                            pts_2d = project_points_to_image(pts3, camera_matrix)
                            # 3D 点经针孔模型(K)投影 → 图像 2D 像素坐标
                            img_bgr = draw_trajectory_on_image(img_bgr, pts_2d)
                            # 按队列顺序把 2D 点连成轨迹, 画在原图上
                    cv2.imshow(f"Piper: {cam_name}", img_bgr)   # 显示(有叠加则画完再显示)
                    cv2.waitKey(1) # 1ms 事件泵——刷新窗口且不阻塞控制循环

                # ── 8f. PAUSED: arm holds pose, loop continues ───────────
                # 异步等块(await_chunk)同样保持: 不写电机,拍照走,块到即续。
                if state == LoopState.PAUSED or action_pose_axisAngle is None:
                    # 计算此前环节已经消耗的时间
                    elapsed = time.perf_counter() - t0
                    # 在日志里记录本拍中完成各种计算所需要的时间
                    diag["work_ms"] = elapsed * 1000.0
                    # 总时间不足 33ms 的情况下通过 sleep 补齐
                    if elapsed < 1.0 / args.fps:
                        time.sleep(1.0 / args.fps - elapsed)
                    # 把当前这一拍的关键状态写成一行，追加到控制日志 CSV
                    log_tick()
                    # 立即结束本轮循环体，跳过后面所有剩余语句，直接回到循环开头
                    continue

                # ── 8g. INFERENCE: IK + write to motors ──────────────────
                
                action_dict = {
                    "ee.x": float(action_pose_axisAngle[0]),
                    "ee.y": float(action_pose_axisAngle[1]),
                    "ee.z": float(action_pose_axisAngle[2]),
                    "ee.wx": float(action_pose_axisAngle[3]),
                    "ee.wy": float(action_pose_axisAngle[4]),
                    "ee.wz": float(action_pose_axisAngle[5]),
                    "ee.gripper_pos": float(action_pose_axisAngle[6]),
                }
                observation_dict = {
                    f"{name}.pos": float(current_joints[i])
                    for i, name in enumerate(ARM_JOINTS)
                }

                if step_count < 5 or step_count % 100 == 0:
                    logger.info(
                        f"  action: [{action_pose_axisAngle[0]:.4f}, {action_pose_axisAngle[1]:.4f}, {action_pose_axisAngle[2]:.4f}, "
                        f"{action_pose_axisAngle[3]:.4f}, {action_pose_axisAngle[4]:.4f}, {action_pose_axisAngle[5]:.4f}, grip={action_pose_axisAngle[6]:.3f}]"
                    )
                    logger.info(f"  current_joints: {current_joints}")

                ik_failed = False
                try:
                    result = ik_pipeline((action_dict, observation_dict))
                except Exception as e:
                    logger.warning(f"IK failed: {e}, skipping action")
                    ik_failed = True
                    diag["skip_reason"] = "ik_failed"

                if not ik_failed:
                    joint_values = np.array(
                        [result.get(f"{name}.pos", 0.0) for name in ARM_JOINTS]
                    )
                    if step_count < 5 or step_count % 100 == 0:
                        logger.info(f"  IK result joints: {joint_values}")
                        logger.info(f"  joint delta: {joint_values - current_joints}")
                    piper.write_joints(joint_values)

                    gripper_value = float(action_pose_axisAngle[6])
                    if gripper is not None:
                        kp, kd, pos_rad = gripper_norm_to_external(
                            gripper_value, args.gripper_kp, args.gripper_kd
                        )
                        gripper.send_command(kp=kp, kd=kd, position=pos_rad)

                    diag.update(
                        ik_ok=True, skip_reason=None, ik_joints_rad=joint_values,
                        gripper=gripper_value,
                        ee_delta_m=float(np.linalg.norm(action_pose_axisAngle[:3] - current_endEffector_pose_axisAngle[:3])),
                        joint_delta_max_rad=float(np.max(np.abs(joint_values - current_joints))),
                    )
                    plan_idx += 1  # 该动作已真正写入电机——融合对齐锚前进

                step_count += 1

                # Single-chunk mode: return to PAUSED after the whole chunk REALLY
                # executed (此拍队尾动作已写入电机, plan_idx 已越过队尾;
                # IK 失败的拍不前进也不丢动作, 下拍重试同一动作)。
                last_of_chunk = single_chunk and plan_idx - 1 >= len(action_queue)
                if last_of_chunk:
                    single_chunk = False
                    state = LoopState.PAUSED
                    action_queue.clear()
                    left = 0
                    plan_idx = 1
                    logger.info("Chunk executed — back to PAUSED")

                elapsed = time.perf_counter() - t0
                diag["work_ms"] = elapsed * 1000.0
                if elapsed < 1.0 / args.fps:
                    time.sleep(1.0 / args.fps - elapsed)
                log_tick()

                if step_count % 100 == 0:
                    logger.info(
                        f"Step {step_count}: EE pos [{current_endEffector_pose_axisAngle[0]:.3f}, {current_endEffector_pose_axisAngle[1]:.3f}, {current_endEffector_pose_axisAngle[2]:.3f}]"
                    )

    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"Error during control loop: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cv2.destroyAllWindows()
        for cam_name, camera in cameras.items():
            try:
                camera.disconnect()
            except Exception:
                pass
        if ctrl_log is not None:
            try:
                ctrl_log.close()
            except Exception:
                logger.exception("Failed to write control log")
        # Always return to safe pose before disconnecting
        try:
            move_to_safe(piper, gripper, args.gripper_kp, args.gripper_kd)
        except Exception as e2:
            logger.warning(f"Failed to move to safe pose: {e2}")
            input("Robot is NOT at safe pose. Press Enter to disable motors anyway...")
        if gripper is not None:
            gripper.disconnect()
        piper.disconnect()
        logger.info(f"Disconnected after {step_count} steps")


if __name__ == "__main__":
    main()
