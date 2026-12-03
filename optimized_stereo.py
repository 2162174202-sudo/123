"""
单组双目或正面、侧面双目融合 (MediaPipe Tasks) -> PiPER MuJoCo 实时仿真

前提：已通过 stereo_calibrate.py 生成 stereo_calib.npz（会自动沿用标定时记录的左右相机地址）。
macOS 运行方式（必须使用 mjpython 启动 MuJoCo 图形界面）：
    conda activate teleop
    mjpython stereo_to_piper_mujoco.py

操作提示：
  - 按 MuJoCo 窗口里的 [R] 重新将当前人手位置设为机械臂工作空间中心；
  - 按 [Backspace] 复位方块位置；关闭窗口退出。
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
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

from dual_stereo import ArmObservation, fuse_arm_observations, load_side_rotation, map_arm_target, reconstruct_arm
from stereo_calibrate import StereoFrameReader, calibrated_inputs, load_calibration, validate_stereo_inputs
from webcam_to_piper_mujoco import (
    GRIPPER_MAX_OPEN,
    HAND_TIP_INDICES,
    HAND_WRIST,
    MP_LEFT_SHOULDER,
    MP_LEFT_WRIST,
    MP_RIGHT_SHOULDER,
    MP_RIGHT_WRIST,
    R_GRASP_DOWN,
    ROBOT_HOME_POS,
    WS_MAX,
    WS_MIN,
    build_piper_model,
    compute_grasp_openness,
    match_hand_side,
)

MP_LEFT_ELBOW = 13
MP_RIGHT_ELBOW = 14
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


@dataclass
class StereoTeleopState:
    lock: threading.Lock = field(default_factory=threading.Lock)
    target_pos: np.ndarray = field(default_factory=lambda: ROBOT_HOME_POS.copy())
    grasp: float = 0.0
    tracking_ok: bool = False
    tracking_source: str = "WAIT"
    wrist_depth_m: float = 0.0
    fps: float = 0.0
    preview_jpeg: Optional[bytes] = None
    recenter_requested: bool = False
    stop_requested: bool = False
    error_msg: Optional[str] = None


def annotate_single_view(
    frame_bgr: np.ndarray,
    pose_norm,
    hand_res,
    hand_side: str,
    view_label: str,
) -> np.ndarray:
    """在单路画面上叠加双臂骨架（肩-肘-腕）、置信度标注与双手 21 关键点。"""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    if pose_norm is not None:
        # 肩线
        ls, rs = pose_norm[MP_LEFT_SHOULDER], pose_norm[MP_RIGHT_SHOULDER]
        if getattr(ls, "visibility", 1.0) >= 0.35 and getattr(rs, "visibility", 1.0) >= 0.35:
            cv2.line(
                vis,
                (int(ls.x * w), int(ls.y * h)),
                (int(rs.x * w), int(rs.y * h)),
                (180, 180, 180),
                2,
                cv2.LINE_AA,
            )

        arm_specs = (
            ("left", (MP_LEFT_SHOULDER, MP_LEFT_ELBOW, MP_LEFT_WRIST), (80, 220, 120)),
            ("right", (MP_RIGHT_SHOULDER, MP_RIGHT_ELBOW, MP_RIGHT_WRIST), (60, 190, 255)),
        )
        for side, (s_i, e_i, w_i), color in arm_specs:
            is_ctrl = side == hand_side
            thickness = 5 if is_ctrl else 2
            pts = []
            vis_scores = []
            for idx in (s_i, e_i, w_i):
                lm = pose_norm[idx]
                pts.append((int(lm.x * w), int(lm.y * h)))
                vis_scores.append(float(getattr(lm, "visibility", 1.0)))

            if vis_scores[0] >= 0.35 and vis_scores[1] >= 0.35:
                cv2.line(vis, pts[0], pts[1], color, thickness, cv2.LINE_AA)
            if vis_scores[1] >= 0.35 and vis_scores[2] >= 0.35:
                cv2.line(vis, pts[1], pts[2], color, thickness, cv2.LINE_AA)

            tag_prefix = "R" if side == "right" else "L"
            for name, pt, sc in zip(("S", "E", "W"), pts, vis_scores):
                if sc >= 0.35:
                    radius = 9 if is_ctrl else 5
                    cv2.circle(vis, pt, radius, color, -1, cv2.LINE_AA)
                    cv2.circle(vis, pt, radius, (255, 255, 255), 2, cv2.LINE_AA)
                    if is_ctrl:
                        cv2.putText(
                            vis,
                            f"{tag_prefix}_{name} {sc:.2f}",
                            (pt[0] + 10, pt[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (255, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )

    if hand_res and hand_res.hand_landmarks:
        for hand_lms in hand_res.hand_landmarks:
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms]
            for a, b in HAND_CONNECTIONS:
                cv2.line(vis, pts[a], pts[b], (255, 230, 80), 2, cv2.LINE_AA)
            for idx, p in enumerate(pts):
                r = 6 if idx in HAND_TIP_INDICES or idx == HAND_WRIST else 3
                c = (0, 120, 255) if idx in HAND_TIP_INDICES else (255, 255, 255)
                cv2.circle(vis, p, r, c, -1, cv2.LINE_AA)

    cv2.rectangle(vis, (10, h - 42), (175, h - 10), (20, 20, 20), -1)
    cv2.putText(vis, view_label, (20, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2, cv2.LINE_AA)
    return vis


def build_stereo_preview_jpeg(
    observations,
    hand_side: str,
    tracking_source: str,
    wrist_depth_m: float,
    target_pos: np.ndarray,
    grasp: float,
    fps: float,
) -> Optional[bytes]:
    """Show the front and side stereoscopic images along with the active tracking source."""
    rows = []
    for label, observation in zip(("FRONT", "SIDE"), observations):
        if observation is None:
            continue
        views = [annotate_single_view(frame, pose, hands, hand_side, f"{label} {eye}")
                 for (frame, pose, hands), eye in zip(observation.views, ("LEFT", "RIGHT"))]
        row = np.hstack(views)
        rows.append(cv2.resize(row, (1280, round(row.shape[0] * 1280 / row.shape[1]))))
    if not rows:
        return None
    disp = np.vstack(rows)

    # 顶部 HUD 信息条
    cv2.rectangle(disp, (0, 0), (disp.shape[1], 56), (18, 18, 18), -1)
    status_color = (70, 235, 110) if tracking_source in ("FRONT", "SIDE", "FRONT+SIDE") else (70, 150, 255)
    hud_text = (
        f"[{tracking_source}]  FPS: {fps:4.1f}  |  Depth: {wrist_depth_m:.2f}m  |  "
        f"Target: [{target_pos[0]:.2f}, {target_pos[1]:.2f}, {target_pos[2]:.2f}]m"
    )
    cv2.putText(disp, hud_text, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.62, status_color, 2, cv2.LINE_AA)

    # 右上角抓取度进度条
    bx0, bw = disp.shape[1] - 250, 140
    cv2.putText(disp, f"Grasp {grasp:.2f}", (bx0 - 118, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.rectangle(disp, (bx0, 18), (bx0 + bw, 38), (70, 70, 70), -1)
    bar_color = (int(60 + 195 * grasp), int(220 - 150 * grasp), 70)
    cv2.rectangle(disp, (bx0, 18), (bx0 + int(bw * grasp), 38), bar_color, -1)

    ok, buf = cv2.imencode(".jpg", disp, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return buf.tobytes() if ok else None


def start_preview_server(state: StereoTeleopState, port: int) -> ThreadingHTTPServer:
    """启动轻量级本地 MJPEG 浏览器预览服务（不占用 macOS 主线程，与 mjpython 零冲突）。"""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                html = (
                    "<html><head><meta charset='utf-8'><title>Stereo Arm Tracking Preview</title>"
                    "<style>body{margin:0;background:#111;display:flex;justify-content:center;align-items:center;height:100vh;}"
                    "img{max-width:100%;max-height:100vh;border:1px solid #333;}</style></head>"
                    "<body><img src='/stream.mjpg'/></body></html>"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            elif self.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                self.end_headers()
                try:
                    while True:
                        with state.lock:
                            if state.stop_requested:
                                break
                            jpg = state.preview_jpeg
                        if jpg is not None:
                            self.wfile.write(
                                b"--FRAME\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(jpg)).encode()
                                + b"\r\n\r\n"
                                + jpg
                                + b"\r\n"
                            )
                        time.sleep(0.04)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def stereo_grasp_score(landmarks):
    """Combine finger curl with the existing palm-normalized distance score."""
    if len(landmarks) != 21:
        return None
    points = np.asarray([(p.x, p.y, p.z) for p in landmarks])
    if not np.isfinite(points).all():
        return None
    finger_scores = []
    for base in (5, 9, 13, 17):
        bones = np.diff(points[base:base + 4], axis=0)
        lengths = np.linalg.norm(bones, axis=1)
        if np.min(lengths) < 1e-6:
            continue
        directions = bones / lengths[:, None]
        cosines = np.sum(directions[:-1] * directions[1:], axis=1)
        total_bend = np.degrees(np.arccos(np.clip(cosines, -1, 1))).sum()
        finger_scores.append(np.clip((total_bend - 25.0) / 95.0, 0.0, 1.0))
    if len(finger_scores) < 3:
        return None
    curl = np.median(finger_scores)
    score = 0.8 * curl + 0.2 * compute_grasp_openness(landmarks)
    return float(np.clip((score - 0.12) / 0.76, 0.0, 1.0))


@dataclass
class StereoObservation:
    timestamp: float
    arm: Optional[ArmObservation]
    grasp_samples: list[float]
    views: list


class StereoPairVision:
    """Each eye keeps its own MediaPipe tracker and video timestamps."""

    def __init__(self, stack, calibration, hand_side):
        self.calibration = calibration
        self.size = tuple(int(n) for n in calibration["image_size"])
        inference_scale = min(1., 1280. / max(self.size))
        self.inference_size = tuple(round(value * inference_scale) for value in self.size)
        self.hand_side = hand_side
        self.shoulder_index = MP_RIGHT_SHOULDER if hand_side == "right" else MP_LEFT_SHOULDER
        self.wrist_index = MP_RIGHT_WRIST if hand_side == "right" else MP_LEFT_WRIST
        self.last_timestamp_ms = -1
        self.poses = []
        self.hands = []
        model_dir = Path(__file__).resolve().parent / "models" / "mediapipe"
        pose_model = (model_dir / "pose_landmarker_lite.task").read_bytes()
        hand_model = (model_dir / "hand_landmarker.task").read_bytes()
        for _ in range(2):
            self.poses.append(stack.enter_context(vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_buffer=pose_model),
                    running_mode=vision.RunningMode.VIDEO,
                    num_poses=1,
                    min_pose_detection_confidence=.5,
                    min_pose_presence_confidence=.5,
                    min_tracking_confidence=.5,
                )
            )))
            self.hands.append(stack.enter_context(vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_buffer=hand_model),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_detection_confidence=.5,
                    min_hand_presence_confidence=.5,
                    min_tracking_confidence=.5,
                )
            )))

    def detect(self, frames):
        frame_l, frame_r, timestamp = frames
        ts_ms = max(self.last_timestamp_ms + 1, int(timestamp * 1000))
        self.last_timestamp_ms = ts_ms
        views = []
        grasp_samples = []
        for frame, pose, hands in zip((frame_l, frame_r), self.poses, self.hands):
            if frame.shape[1::-1] != self.inference_size:
                frame = cv2.resize(frame, self.inference_size, interpolation=cv2.INTER_AREA)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = pose.detect_for_video(image, ts_ms)
            pose_norm = result.pose_landmarks[0] if result.pose_landmarks else None
            wrist = None if pose_norm is None else pose_norm[self.wrist_index]
            elbow_index = 14 if self.hand_side == "right" else 13
            crop_bounds = None
            if wrist is not None and wrist.visibility >= .45:
                height, width = frame.shape[:2]
                elbow = pose_norm[elbow_index]
                forearm = np.hypot((wrist.x-elbow.x)*width, (wrist.y-elbow.y)*height)
                radius = max(60., forearm * .65)
                cx, cy = wrist.x*width, wrist.y*height
                x0,y0=max(0,int(cx-radius)),max(0,int(cy-radius))
                x1,y1=min(width,int(cx+radius)),min(height,int(cy+radius))
                if x1-x0 >= 40 and y1-y0 >= 40:
                    crop_bounds = (x0,y0,x1,y1)
            if crop_bounds is None:
                hand_result = hands.detect_for_video(image, ts_ms)
            else:
                x0,y0,x1,y1 = crop_bounds
                patch = cv2.resize(frame[y0:y1,x0:x1], (256,256))
                patch_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                       data=cv2.cvtColor(patch, cv2.COLOR_BGR2RGB))
                hand_result = hands.detect_for_video(patch_image, ts_ms)
                for hand_points in hand_result.hand_landmarks:
                    for point in hand_points:
                        point.x = (x0+point.x*(x1-x0))/width
                        point.y = (y0+point.y*(y1-y0))/height
                        point.z *= (x1-x0)/width
            views.append((frame, pose_norm, hand_result))
            for i, landmarks in enumerate(hand_result.hand_landmarks or []):
                labels = hand_result.handedness or []
                label = labels[i] if i < len(labels) else None
                if match_hand_side(landmarks, label, pose_norm) == self.hand_side:
                    world = hand_result.hand_world_landmarks or []
                    score = stereo_grasp_score(world[i] if i < len(world) else landmarks)
                    if score is not None:
                        grasp_samples.append(score)

        arm = reconstruct_arm(views[0][1], views[1][1], self.calibration,
                              self.shoulder_index, self.wrist_index, timestamp)
        return StereoObservation(timestamp, arm, grasp_samples, views)


def stereo_vision_worker(state, calibrations, camera_inputs, hand_side, scale, ema_alpha,
                         side_to_front, max_skew_s, preview):
    try:
        with ExitStack() as stack:
            readers = [stack.enter_context(StereoFrameReader(label, **options))
                       for label, options in zip(("FRONT", "SIDE"), camera_inputs)]
            detectors = [StereoPairVision(stack, calibration, hand_side) for calibration in calibrations]
            executor = stack.enter_context(ThreadPoolExecutor(max_workers=len(readers)))
            track_stereo(state, readers, detectors, executor, hand_side, scale, ema_alpha,
                         side_to_front, max_skew_s, preview)
    except Exception as error:
        with state.lock:
            state.error_msg = str(error)
            state.stop_requested = True


def track_stereo(state, readers, detectors, executor, hand_side, scale, ema_alpha,
                 side_to_front, max_skew_s, preview):
    captures = [0.] * len(readers)
    observations = [None, None]
    neutral = None
    last_control_sample = None
    smooth_target = ROBOT_HOME_POS.copy()
    smooth_grasp = 0.
    last_grasp_time = None
    last_frame_time = time.monotonic()
    fps = 0.
    max_age_s = .25

    while True:
        with state.lock:
            if state.stop_requested:
                return
            if state.recenter_requested:
                neutral = None
                observations = [None, None]
                last_control_sample = None
                state.recenter_requested = False
                state.tracking_ok = False
                state.tracking_source = "WAIT"

        jobs = {}
        for i, (reader, detector) in enumerate(zip(readers, detectors)):
            frames = reader.read(after=captures[i], max_age_s=max_age_s)
            if frames is not None:
                captures[i] = frames[2]
                jobs[i] = executor.submit(detector.detect, frames)

        sample_time = time.monotonic()
        if not jobs:
            if sample_time - max(captures) > max_age_s:
                with state.lock:
                    state.tracking_ok = False
                    state.tracking_source = "WAIT"
                    state.wrist_depth_m = 0.
                    state.fps = 0.
                    state.preview_jpeg = None
            time.sleep(.005)
            continue

        fresh = []
        for i, job in jobs.items():
            observations[i] = job.result()
            fresh.append(observations[i])
        recent = [obs if obs is not None and sample_time - obs.timestamp <= max_age_s else None
                  for obs in observations]
        front, side = (obs.arm if obs is not None else None for obs in recent)
        relative, tracking_source = fuse_arm_observations(front, side, side_to_front, max_skew_s)
        wrist_depth = 0.
        if relative is not None:
            used = (front, side) if tracking_source == "FRONT+SIDE" else (
                (front,) if tracking_source == "FRONT" else (side,)
            )
            wrist_depth = used[0].wrist_depth
            control_sample = tracking_source, *(obs.timestamp for obs in used)
            if control_sample != last_control_sample:
                if neutral is None:
                    neutral = relative.copy()
                raw_target = map_arm_target(relative, neutral, ROBOT_HOME_POS, WS_MIN, WS_MAX, scale)
                smooth_target += ema_alpha * (raw_target - smooth_target)
                last_control_sample = control_sample

        # Update grasp independently with new hand samples, even when the arm is occluded.
        with_grasp = [obs for obs in fresh if obs.grasp_samples]
        if with_grasp:
            newest = max(obs.timestamp for obs in with_grasp)
            values = [score for obs in with_grasp if newest - obs.timestamp <= max_skew_s
                      for score in obs.grasp_samples]
            weight = 1. if last_grasp_time is None else -np.expm1(-min(newest - last_grasp_time, .25) / .10)
            if weight > 0.:
                smooth_grasp += float(weight * (np.mean(values) - smooth_grasp))
                last_grasp_time = newest

        fps = .9 * fps + .1 / max(sample_time - last_frame_time, 1e-4)
        last_frame_time = sample_time
        preview_jpeg = build_stereo_preview_jpeg(
            recent, hand_side, tracking_source, wrist_depth, smooth_target, smooth_grasp, fps
        ) if preview else None
        with state.lock:
            state.target_pos = smooth_target.copy()
            state.grasp = smooth_grasp
            state.tracking_ok = relative is not None
            state.tracking_source = tracking_source
            state.wrist_depth_m = wrist_depth
            state.fps = fps
            state.preview_jpeg = preview_jpeg


def main():
    parser = argparse.ArgumentParser(description="正面与侧面双目 3D 跟踪 -> PiPER MuJoCo 仿真")
    parser.add_argument("--calib", "--front-calib", default="stereo_calib.npz", help="正面双目标定文件路径")
    parser.add_argument("--left", type=str, default=None, help="覆盖左相机 URL 或索引（默认读标定文件）")
    parser.add_argument("--right", type=str, default=None, help="覆盖右相机 URL 或索引（默认读标定文件）")
    parser.add_argument("--front-sbs", help="覆盖正面双目拼接帧的设备索引或 URL")
    parser.add_argument("--side-calib", help="侧面双目标定 .npz")
    parser.add_argument("--side-sbs", help="覆盖侧面双目拼接帧的设备索引或 URL")
    parser.add_argument("--rig-calib", help="两台双目相机的组间外参 .npz")
    parser.add_argument("--max-skew-ms", type=float, default=50., help="正侧面融合的最大帧间接收时间差，默认 50 ms")
    parser.add_argument("--hand", choices=("right", "left"), default="right", help="控制机械臂的人手侧（默认 right）")
    parser.add_argument("--scale", type=float, default=1.0, help="真实 3D 位移到机械臂的缩放比例（默认 1.0）")
    parser.add_argument("--ema", type=float, default=0.30, help="EMA 平滑系数 (0~1]（默认 0.30）")
    parser.add_argument("--preview-port", type=int, default=8090, help="浏览器实时标注预览端口（0 为关闭，默认 8090）")
    args = parser.parse_args()

    if (args.side_calib is None) != (args.rig_calib is None) or (args.side_sbs is not None and args.side_calib is None):
        parser.error("启用侧面双目需要同时提供 --side-calib 和 --rig-calib")
    if not np.isfinite(args.scale) or args.scale <= 0 or not 0 < args.ema <= 1:
        parser.error("--scale 须为正数，--ema 取值为 (0, 1]")
    if not np.isfinite(args.max_skew_ms) or args.max_skew_ms <= 0:
        parser.error("--max-skew-ms 须为正数")
    try:
        calibrations = [load_calibration(args.calib)]
        camera_inputs = [calibrated_inputs(calibrations[0], sbs=args.front_sbs, left=args.left, right=args.right)]
        side_to_front = None
        if args.side_calib is not None:
            calibrations.append(load_calibration(args.side_calib))
            camera_inputs.append(calibrated_inputs(calibrations[1], sbs=args.side_sbs))
            side_to_front = load_side_rotation(args.rig_calib, args.calib, args.side_calib)
        validate_stereo_inputs(*camera_inputs)
    except (OSError, ValueError, KeyError) as error:
        parser.error(f"相机标定参数有误：{error}")

    model_dir = os.path.join(os.path.dirname(__file__), "models", "agilex_piper")
    model = build_piper_model(os.path.join(model_dir, "scene_grasp.xml"))
    ik_model = build_piper_model(os.path.join(model_dir, "scene.xml"))
    data = mujoco.MjData(model)

    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.ctrl[6] = GRIPPER_MAX_OPEN
    mujoco.mj_forward(model, data)

    configuration = mink.Configuration(ik_model)
    configuration.update(data.qpos[: ik_model.nq])

    ee_task = mink.FrameTask(
        frame_name="pinch_site",
        frame_type="site",
        position_cost=1.0,
        orientation_cost=0.08,
        lm_damping=1e-3,
    )
    damping_task = mink.DampingTask(ik_model, cost=1e-2)
    posture_task = mink.PostureTask(ik_model, cost=1e-3)
    posture_task.set_target_from_configuration(configuration)
    tasks = [ee_task, damping_task, posture_task]
    limits = [mink.ConfigurationLimit(ik_model)]

    mocap_id = model.body("target_mocap").mocapid[0]
    target_geom_id = model.geom("target_sphere").id

    state = StereoTeleopState()
    preview_server = start_preview_server(state, args.preview_port) if args.preview_port > 0 else None
    worker = threading.Thread(
        target=stereo_vision_worker,
        args=(
            state,
            calibrations,
            camera_inputs,
            args.hand,
            args.scale,
            args.ema,
            side_to_front,
            args.max_skew_ms / 1000.,
            args.preview_port > 0,
        ),
        daemon=True,
    )
    worker.start()

    mode = "正面与侧面双目融合" if side_to_front is not None else "正面单组双目"
    print(f"已启动{mode}遥操作（控制手: {args.hand}）")
    if preview_server is not None:
        print(f"浏览器实时骨架标注预览: http://localhost:{args.preview_port}")
    print("提示：在 MuJoCo 窗口按 [R] 重新标定人手零点，按 [Backspace] 复位场景，关闭窗口退出。")

    def key_callback(keycode: int):
        if keycode in (ord("r"), ord("R")):
            with state.lock:
                state.recenter_requested = True
            print("已请求重新标定双目人手零点。")

    control_dt = 0.02
    sim_steps_per_ctrl = max(1, int(round(control_dt / model.opt.timestep)))
    last_log_t = time.monotonic()

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        viewer.cam.lookat[:] = [0.25, 0.0, 0.14]
        viewer.cam.distance = 0.95
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -25.0

        try:
            while viewer.is_running():
                step_start = time.monotonic()

                with state.lock:
                    if state.error_msg:
                        print(f"错误: {state.error_msg}")
                        break
                    target_pos = state.target_pos.copy()
                    grasp = state.grasp
                    tracking_ok = state.tracking_ok
                    tracking_source = state.tracking_source
                    wrist_z = state.wrist_depth_m
                    fps = state.fps

                data.mocap_pos[mocap_id] = target_pos
                model.geom_rgba[target_geom_id] = np.array([
                    0.15 + 0.80 * grasp,
                    0.90 - 0.60 * grasp,
                    0.35 - 0.20 * grasp,
                    0.65 if tracking_ok else 0.25,
                ], dtype=np.float32)

                T_wt = mink.SE3.from_rotation_and_translation(
                    rotation=mink.SO3.from_matrix(R_GRASP_DOWN),
                    translation=target_pos,
                )
                ee_task.set_target(T_wt)

                for _ in range(6):
                    vel = mink.solve_ik(
                        configuration, tasks, dt=control_dt, solver="daqp", damping=1e-3, limits=limits
                    )
                    configuration.integrate_inplace(vel, control_dt)

                data.ctrl[:6] = configuration.q[:6]
                data.ctrl[6] = (1.0 - grasp) * GRIPPER_MAX_OPEN

                for _ in range(sim_steps_per_ctrl):
                    mujoco.mj_step(model, data)

                viewer.sync()

                if step_start - last_log_t > 2.0:
                    ee_pos = data.site_xpos[model.site("pinch_site").id]
                    err_mm = np.linalg.norm(ee_pos - target_pos) * 1000.0
                    print(
                        f"[{tracking_source}] "
                        f"stereo={fps:4.1f}fps | depth={wrist_z:.2f}m | "
                        f"target={np.round(target_pos, 3)} | err={err_mm:4.1f}mm | grasp={grasp:.2f}"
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
            if preview_server is not None:
                preview_server.shutdown()
            worker.join(timeout=1.5)
            print("已停止双目 PiPER 仿真。")


if __name__ == "__main__":
    main()
