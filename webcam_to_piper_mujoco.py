"""
Mac 摄像头实时手部识别 (MediaPipe Tasks) -> 松灵 PiPER 机械臂 MuJoCo + mink 仿真抓取

macOS 运行方式（必须使用 mjpython 启动 MuJoCo 图形界面）：
    conda activate teleop
    mjpython webcam_to_piper_mujoco.py

离线自检模式（不打开摄像头，自动演示抓起红色方块放到绿色区域）：
    mjpython webcam_to_piper_mujoco.py --demo
"""

import argparse
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import mink
import mujoco
import mujoco.viewer
import numpy as np


# MediaPipe 关键点索引
MP_LEFT_SHOULDER = 11
MP_RIGHT_SHOULDER = 12
MP_LEFT_WRIST = 15
MP_RIGHT_WRIST = 16
HAND_WRIST = 0
HAND_MCP_INDICES = (5, 9, 13, 17)
HAND_TIP_INDICES = (8, 12, 16, 20)

# PiPER 桌面工作空间安全边界（单位：米，base_link 位于原点）
WS_MIN = np.array([0.16, -0.26, 0.020], dtype=np.float64)
WS_MAX = np.array([0.46, 0.26, 0.420], dtype=np.float64)
ROBOT_HOME_POS = np.array([0.30, 0.00, 0.22], dtype=np.float64)

# 末端夹爪竖直朝下抓取姿态（pinch_site 的 +Z 朝世界 -Z）
R_GRASP_DOWN = np.array([
    [1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
    [0.0, 0.0, -1.0],
], dtype=np.float64)

# PiPER 夹爪最大单指行程（米）：0.035 = 全张开，0.0 = 全闭合
GRIPPER_MAX_OPEN = 0.035


@dataclass
class TeleopState:
    """线程共享的视觉遥操作状态。"""
    lock: threading.Lock = field(default_factory=threading.Lock)
    target_pos: np.ndarray = field(default_factory=lambda: ROBOT_HOME_POS.copy())
    grasp: float = 0.0  # 0.0=张开, 1.0=握紧
    tracking_ok: bool = False
    fps: float = 0.0
    recenter_requested: bool = False
    stop_requested: bool = False
    error_msg: Optional[str] = None


def mp_world_to_smpl(lm) -> np.ndarray:
    """MediaPipe world landmark -> 右手系 (X向左, Y向上, Z朝向相机)。"""
    return np.array([lm.x, -lm.y, -lm.z], dtype=np.float64)


def compute_grasp_openness(
    hand_landmarks,
    open_ratio: float = 1.85,
    closed_ratio: float = 0.95,
) -> float:
    """指尖到手腕的掌骨归一化距离 -> 连续抓取度 [0, 1]（0 张开 -> 1 握紧）。"""
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float64)
    wrist = pts[HAND_WRIST]
    palm_scale = float(np.mean([np.linalg.norm(pts[i] - wrist) for i in HAND_MCP_INDICES]))
    if palm_scale < 1e-6:
        return 0.0
    tip_dist = float(np.mean([np.linalg.norm(pts[i] - wrist) for i in HAND_TIP_INDICES]))
    ratio = tip_dist / palm_scale
    return float(np.clip((open_ratio - ratio) / max(open_ratio - closed_ratio, 1e-4), 0.0, 1.0))


def match_hand_side(hand_norm_lms, handedness_list, pose_norm_lms) -> str:
    """匹配检测到的手属于人体物理左手还是右手。"""
    if pose_norm_lms is not None:
        hx, hy = hand_norm_lms[HAND_WRIST].x, hand_norm_lms[HAND_WRIST].y
        lw, rw = pose_norm_lms[MP_LEFT_WRIST], pose_norm_lms[MP_RIGHT_WRIST]
        d_l = (hx - lw.x) ** 2 + (hy - lw.y) ** 2
        d_r = (hx - rw.x) ** 2 + (hy - rw.y) ** 2
        if min(d_l, d_r) < 0.04:
            return "left" if d_l <= d_r else "right"
    if handedness_list:
        label = handedness_list[0].category_name.lower()
        return "right" if label == "left" else "left"
    return "right"


def vision_worker(
    state: TeleopState,
    camera_index: int,
    hand_side: str,
    scale: float,
    ema_alpha: float,
):
    """后台线程：读取摄像头 + MediaPipe Tasks 识别手腕相对位置与抓握开合度。"""
    pose_path = os.path.join("models", "mediapipe", "pose_landmarker_lite.task")
    hand_path = os.path.join("models", "mediapipe", "hand_landmarker.task")
    for p in (pose_path, hand_path):
        if not os.path.exists(p):
            with state.lock:
                state.error_msg = f"未找到 MediaPipe 模型文件: {p}"
                state.stop_requested = True
            return

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        with state.lock:
            state.error_msg = f"无法打开摄像头 (index={camera_index})，请检查 macOS 相机权限。"
            state.stop_requested = True
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

    pose_opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=pose_path),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    hand_opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=hand_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    s_idx = MP_RIGHT_SHOULDER if hand_side == "right" else MP_LEFT_SHOULDER
    w_idx = MP_RIGHT_WRIST if hand_side == "right" else MP_LEFT_WRIST

    origin_rel: Optional[np.ndarray] = None
    smooth_target = ROBOT_HOME_POS.copy()
    smooth_grasp = 0.0
    start_t = time.monotonic()
    last_ts_ms = -1
    prev_t = start_t
    fps_ema = 30.0

    with (
        vision.PoseLandmarker.create_from_options(pose_opts) as pose_lm,
        vision.HandLandmarker.create_from_options(hand_opts) as hand_lm,
    ):
        try:
            while True:
                with state.lock:
                    if state.stop_requested:
                        break
                    if state.recenter_requested:
                        origin_rel = None
                        state.recenter_requested = False

                ret, frame_bgr = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

                now = time.monotonic()
                fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / max(now - prev_t, 1e-4))
                prev_t = now

                ts_ms = int((now - start_t) * 1000)
                if ts_ms <= last_ts_ms:
                    ts_ms = last_ts_ms + 1
                last_ts_ms = ts_ms

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

                pose_res = pose_lm.detect_for_video(mp_img, ts_ms)
                hand_res = hand_lm.detect_for_video(mp_img, ts_ms)

                pose_norm = pose_res.pose_landmarks[0] if pose_res.pose_landmarks else None
                pose_world = pose_res.pose_world_landmarks[0] if pose_res.pose_world_landmarks else None

                tracking_ok = False
                if pose_norm is not None and pose_world is not None:
                    vis_s = getattr(pose_norm[s_idx], "visibility", 1.0)
                    vis_w = getattr(pose_norm[w_idx], "visibility", 1.0)
                    if vis_s >= 0.45 and vis_w >= 0.45:
                        p_rel = mp_world_to_smpl(pose_world[w_idx]) - mp_world_to_smpl(pose_world[s_idx])
                        if origin_rel is None:
                            origin_rel = p_rel.copy()
                        delta = p_rel - origin_rel
                        # 映射：人手前伸(+Z)->机械臂前伸(+X)；人手左移(+X)->机械臂左移(+Y)；人手上抬(+Y)->机械臂上抬(+Z)
                        robot_delta = np.array([delta[2], delta[0], delta[1]], dtype=np.float64) * scale
                        raw_target = np.clip(ROBOT_HOME_POS + robot_delta, WS_MIN, WS_MAX)
                        smooth_target = (1.0 - ema_alpha) * smooth_target + ema_alpha * raw_target
                        tracking_ok = True

                if hand_res and hand_res.hand_landmarks:
                    world_hands = hand_res.hand_world_landmarks or []
                    handedness_all = hand_res.handedness or []
                    for i, norm_hand in enumerate(hand_res.hand_landmarks):
                        h_label = handedness_all[i] if i < len(handedness_all) else None
                        side = match_hand_side(norm_hand, h_label, pose_norm)
                        if side == hand_side:
                            src_lms = world_hands[i] if i < len(world_hands) else norm_hand
                            raw_grasp = compute_grasp_openness(src_lms)
                            smooth_grasp = (1.0 - ema_alpha) * smooth_grasp + ema_alpha * raw_grasp

                with state.lock:
                    state.target_pos = smooth_target.copy()
                    state.grasp = float(smooth_grasp)
                    state.tracking_ok = tracking_ok
                    state.fps = float(fps_ema)
        finally:
            cap.release()


def demo_trajectory(t: float):
    """离线演示轨迹：循环抓起红色方块 -> 移到绿色放置区 -> 松开 -> 回原位。"""
    cycle = t % 8.0
    if cycle < 1.5:
        # 移动到红色方块上方
        return np.array([0.32, 0.00, 0.14]), 0.0
    if cycle < 3.0:
        # 下降对准方块
        return np.array([0.32, 0.00, 0.024]), 0.0
    if cycle < 4.0:
        # 闭合夹爪抓住方块
        return np.array([0.32, 0.00, 0.024]), 1.0
    if cycle < 5.2:
        # 提起
        return np.array([0.32, 0.00, 0.16]), 1.0
    if cycle < 6.5:
        # 平移到绿色目标区上方
        return np.array([0.30, -0.14, 0.14]), 1.0
    if cycle < 7.3:
        # 放下并张开夹爪
        return np.array([0.30, -0.14, 0.045]), 0.0
    return ROBOT_HOME_POS.copy(), 0.0


def build_piper_model(scene_xml: str = "models/agilex_piper/scene_grasp.xml") -> mujoco.MjModel:
    """加载 PiPER 场景并在 link6 夹爪远端指垫中心动态挂载 pinch_site（不改动官方 piper.xml）。"""
    spec = mujoco.MjSpec.from_file(scene_xml)
    link6 = spec.body("link6")
    # link7/link8 远端指垫碰撞体位于 link6 坐标系 z=0.120m 处
    link6.add_site(
        name="pinch_site",
        pos=[0.0, 0.0, 0.120],
        size=[0.006, 0.006, 0.006],
        rgba=[0.1, 0.9, 0.2, 0.7],
    )
    return spec.compile()


def main():
    parser = argparse.ArgumentParser(description="MediaPipe Tasks -> 松灵 PiPER MuJoCo + mink 仿真抓取")
    parser.add_argument("--camera", type=int, default=0, help="摄像头索引（默认 0）")
    parser.add_argument("--hand", choices=("right", "left"), default="right", help="控制机械臂的人手侧（默认 right）")
    parser.add_argument("--scale", type=float, default=0.85, help="人手位移到机械臂工作空间的缩放系数（默认 0.85）")
    parser.add_argument("--ema", type=float, default=0.30, help="EMA 平滑系数 (0~1]，越小越稳（默认 0.30）")
    parser.add_argument("--demo", action="store_true", help="离线自动抓取演示模式（不打开摄像头）")
    args = parser.parse_args()

    # sim_model 含桌面可抓取物块（物理仿真），ik_model 仅含机械臂 8 自由度（mink 逆解更快且不干扰自由物体）
    model = build_piper_model("models/agilex_piper/scene_grasp.xml")
    ik_model = build_piper_model("models/agilex_piper/scene.xml")
    data = mujoco.MjData(model)

    # 复位到 home 关键帧并张开夹爪
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.ctrl[6] = GRIPPER_MAX_OPEN
    mujoco.mj_forward(model, data)

    # 初始化 mink 差分逆运动学配置与任务（基于纯机械臂 ik_model）
    configuration = mink.Configuration(ik_model)
    configuration.update(data.qpos[: ik_model.nq])

    ee_task = mink.FrameTask(
        frame_name="pinch_site",
        frame_type="site",
        position_cost=1.0,
        orientation_cost=0.15,
        lm_damping=1e-3,
    )
    damping_task = mink.DampingTask(ik_model, cost=1e-2)
    posture_task = mink.PostureTask(ik_model, cost=1e-3)
    posture_task.set_target_from_configuration(configuration)

    tasks = [ee_task, damping_task, posture_task]
    limits = [mink.ConfigurationLimit(ik_model)]

    # 定位 mocap 球体与材质
    mocap_id = model.body("target_mocap").mocapid[0]
    target_geom_id = model.geom("target_sphere").id

    state = TeleopState()
    worker_thread = None
    if not args.demo:
        worker_thread = threading.Thread(
            target=vision_worker,
            args=(state, args.camera, args.hand, args.scale, args.ema),
            daemon=True,
        )
        worker_thread.start()
        print(f"已启动视觉追踪线程（控制手: {args.hand}，摄像头索引: {args.camera}）")
        print("提示：在 MuJoCo 窗口按 [Backspace] 复位场景，按 [R] 重新标定人手零点，关闭窗口退出。")
    else:
        print("已启动离线自动抓取演示模式（--demo）。")

    def key_callback(keycode: int):
        # 按 R/r 重新将当前人手位置设为工作空间中心
        if keycode in (ord("r"), ord("R")):
            with state.lock:
                state.recenter_requested = True
            print("已请求重新标定人手零点。")

    control_dt = 0.02  # 50 Hz 控制循环
    sim_steps_per_ctrl = max(1, int(round(control_dt / model.opt.timestep)))
    t0 = time.monotonic()
    last_log_t = t0

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        viewer.cam.lookat[:] = [0.25, 0.0, 0.14]
        viewer.cam.distance = 0.95
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -25.0

        try:
            while viewer.is_running():
                step_start = time.monotonic()

                if args.demo:
                    target_pos, grasp = demo_trajectory(step_start - t0)
                    tracking_ok = True
                    fps = 50.0
                else:
                    with state.lock:
                        if state.error_msg:
                            print(f"错误: {state.error_msg}")
                            break
                        target_pos = state.target_pos.copy()
                        grasp = state.grasp
                        tracking_ok = state.tracking_ok
                        fps = state.fps

                # 更新可视化目标球位置与颜色（张开=绿，握紧=橙红）
                data.mocap_pos[mocap_id] = target_pos
                model.geom_rgba[target_geom_id] = np.array([
                    0.15 + 0.80 * grasp,
                    0.90 - 0.60 * grasp,
                    0.35 - 0.20 * grasp,
                    0.60 if tracking_ok else 0.25,
                ], dtype=np.float32)

                # 设置末端 SE3 目标位姿（位置 + 竖直朝下抓取姿态）
                T_wt = mink.SE3.from_rotation_and_translation(
                    rotation=mink.SO3.from_matrix(R_GRASP_DOWN),
                    translation=target_pos,
                )
                ee_task.set_target(T_wt)

                # mink 差分 IK 迭代求解
                for _ in range(3):
                    vel = mink.solve_ik(
                        configuration,
                        tasks,
                        dt=control_dt,
                        solver="daqp",
                        damping=1e-3,
                        limits=limits,
                    )
                    configuration.integrate_inplace(vel, control_dt)

                # 下发 6 轴关节目标 + 连续夹爪开合度
                data.ctrl[:6] = configuration.q[:6]
                data.ctrl[6] = (1.0 - grasp) * GRIPPER_MAX_OPEN

                # 推进 MuJoCo 物理仿真
                for _ in range(sim_steps_per_ctrl):
                    mujoco.mj_step(model, data)

                viewer.sync()

                if step_start - last_log_t > 2.0:
                    ee_pos = data.site_xpos[model.site("pinch_site").id]
                    err_mm = np.linalg.norm(ee_pos - target_pos) * 1000.0
                    print(
                        f"[{'TRACK' if tracking_ok else 'WAIT '}] "
                        f"cam={fps:4.1f}fps | target={np.round(target_pos, 3)} | "
                        f"err={err_mm:4.1f}mm | grasp={grasp:.2f}"
                    )
                    last_log_t = step_start

                elapsed = time.monotonic() - step_start
                if elapsed < control_dt:
                    time.sleep(control_dt - elapsed)
        except KeyboardInterrupt:
            print("收到中断信号，正在退出...")
        finally:
            with state.lock:
                state.stop_requested = True
            if worker_thread is not None:
                worker_thread.join(timeout=1.5)
            print("已停止 PiPER 仿真。")


if __name__ == "__main__":
    main()
