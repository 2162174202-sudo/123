"""
双台 iPhone（DroidCam / MJPEG / 本地摄像头）双目同步采图与棋盘格标定脚本。

运行方式（在 teleop Conda 环境下）：
    python stereo_calibrate.py --square-mm 25.0
（默认左=192.168.1.100、右=192.168.1.102；若物理摆放相反可加 --swap，或手动传 --left / --right）

操作说明：
  1. 将 chessboard_9x6.png 全屏显示在 iPad/显示器上（或打印），用尺子量出单个黑格边长（毫米）填入 --square-mm；
  2. 确保关掉 Mac 浏览器里所有 DroidCam 标签页（避免占线），两台 iPhone 保持亮屏停在 DroidCam 界面；
  3. 当左右画面同时亮起彩色角点时，按 [空格] 采集一组（建议 15~20 组，覆盖远近、上下左右与倾斜角度）；
  4. 采够后按 [S] 自动完成单目 + 双目标定并保存 stereo_calib.npz；
  5. 按 [Q] 退出。
"""

import argparse
from contextlib import ExitStack
import sys
import threading
import time
from typing import Optional, Tuple, Union

import cv2
import numpy as np


def parse_source(src: str) -> Union[int, str]:
    return int(src) if src.isdigit() else src


class LatestFrameReader:
    """独立线程持续抓取最新帧，消除 MJPEG/RTSP 缓冲队列带来的延迟与左右不同步。"""

    def __init__(self, source: Union[int, str], name: str = "cam", resolution=None):
        self.source = source
        self.name = name
        is_sbs_device = resolution is not None and isinstance(source, int)
        backend = cv2.CAP_DSHOW if is_sbs_device and sys.platform == "win32" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(source, backend)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(f"无法打开相机 [{name}]: {source}")
        if is_sbs_device:
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
            # DirectShow restarts the stream when FPS changes, so select MJPEG last.
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._ts: float = 0.0
        self._stopped = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stopped:
            ret, frame = self.cap.read()
            if ret and frame is not None:
                with self._lock:
                    self._frame = frame
                    self._ts = time.monotonic()
            else:
                time.sleep(0.01)

    def read(self) -> Tuple[Optional[np.ndarray], float]:
        frame, timestamp = self.snapshot()
        return (frame.copy(), timestamp) if frame is not None else (None, 0.)

    def snapshot(self) -> Tuple[Optional[np.ndarray], float]:
        """Return a shared frame that callers treat as read-only."""
        with self._lock:
            return self._frame, self._ts

    def release(self):
        self._stopped = True
        self._thread.join(timeout=1.0)
        self.cap.release()


def parse_eye_size(value):
    try:
        width, height = map(int, value.lower().split("x"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("单眼分辨率格式为 宽x高，例如 2000x1200") from error
    if min(width, height) <= 0:
        raise argparse.ArgumentTypeError("单眼分辨率必须为正数")
    return width, height


def split_stereo_frame(frame, eye_size, swap=False):
    width, height = eye_size
    if frame.shape[:2] != (height, 2 * width):
        raise ValueError(f"收到 {frame.shape[1]}x{frame.shape[0]}，预期双目拼接帧 {2 * width}x{height}。"
                         "请核对设备支持的分辨率和标定参数。")
    left, right = frame[:, :width], frame[:, width:]
    return (right, left) if swap else (left, right)


class StereoFrameReader:
    """Read a side-by-side device or two independent streams with capture timestamps."""

    def __init__(self, label, *, sbs=None, eye_size=None, swap=False, left=None, right=None):
        self._stack = ExitStack()
        self._eye_size = eye_size
        self._swap = swap
        try:
            if sbs is None:
                self._left = self._open(left, f"{label} LEFT")
                self._right = self._open(right, f"{label} RIGHT")
            else:
                self._left = self._open(sbs, label, (2 * eye_size[0], eye_size[1]))
                self._right = None
        except Exception:
            self._stack.close()
            raise

    def _open(self, source, label, resolution=None):
        reader = LatestFrameReader(parse_source(source), label, resolution)
        self._stack.callback(reader.release)
        return reader

    def read(self, *, after=0.0, max_age_s=.25, max_skew_s=.060):
        left, l_time = self._left.snapshot()
        if left is None:
            return None
        if self._right is None:
            if l_time <= after or time.monotonic() - l_time > max_age_s:
                return None
            return (*split_stereo_frame(left, self._eye_size, self._swap), l_time)

        right, r_time = self._right.snapshot()
        capture_time = (l_time + r_time) / 2.0
        if (right is None or capture_time <= after or abs(l_time - r_time) > max_skew_s
                or time.monotonic() - min(l_time, r_time) > max_age_s):
            return None
        return left, right, capture_time

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._stack.close()


def load_calibration(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def calibrated_inputs(calib, *, sbs=None, left=None, right=None):
    default_left = str(calib.get("left_src", "http://192.168.1.100:4747/video"))
    default_right = str(calib.get("right_src", "http://192.168.1.102:4747/video"))
    if left is not None or right is not None:
        if sbs is not None:
            raise ValueError("请在拼接帧设备和独立左右画面之间选择一种输入方式。")
        return {"left": left if left is not None else default_left,
                "right": right if right is not None else default_right}
    source = sbs if sbs is not None else str(calib.get("sbs_src", ""))
    if source:
        return {"sbs": source, "eye_size": tuple(int(n) for n in calib["image_size"]),
                "swap": bool(calib.get("sbs_swap", False))}
    return {"left": default_left, "right": default_right}


def validate_stereo_inputs(*camera_inputs):
    sources = [parse_source(options[key]) for options in camera_inputs for key in ("sbs", "left", "right")
               if key in options]
    if not all(source != "" for source in sources) or len(set(sources)) != len(sources):
        raise ValueError("相机视频源必须非空且互不重复，请核对正面与侧面的设备索引或 URL。")


def find_corners(gray: np.ndarray, pattern_size: Tuple[int, int]):
    """检测棋盘格亚像素角点。"""
    found, corners = cv2.findChessboardCornersSB(
        gray,
        pattern_size,
        cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE,
    )
    if found:
        return True, corners.astype(np.float32)

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if not found:
        return False, None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return True, corners


def run_stereo_calibration(
    obj_points,
    img_points_l,
    img_points_r,
    image_size: Tuple[int, int],
    out_path: str,
    left_src: str,
    right_src: str,
    *, sbs_src=None, sbs_swap=False,
):
    print(f"\n开始标定，共 {len(obj_points)} 组有效图像，分辨率 {image_size[0]}x{image_size[1]} ...")
    rms_l, K1, D1, _, _ = cv2.calibrateCamera(obj_points, img_points_l, image_size, None, None)
    rms_r, K2, D2, _, _ = cv2.calibrateCamera(obj_points, img_points_r, image_size, None, None)
    print(f"  左相机单目重投影误差 RMS = {rms_l:.3f} px")
    print(f"  右相机单目重投影误差 RMS = {rms_r:.3f} px")

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
    rms_stereo, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        obj_points,
        img_points_l,
        img_points_r,
        K1,
        D1,
        K2,
        D2,
        image_size,
        criteria=criteria,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )

    R1, R2, P1_rect, P2_rect, Q, _, _ = cv2.stereoRectify(K1, D1, K2, D2, image_size, R, T)
    # 归一化去畸变坐标下的 3x4 投影矩阵（供 cv2.triangulatePoints 直接使用）
    P1_norm = np.hstack([np.eye(3, dtype=np.float64), np.zeros((3, 1), dtype=np.float64)])
    P2_norm = np.hstack([R, T])
    baseline_m = float(np.linalg.norm(T))

    np.savez(
        out_path,
        K1=K1,
        D1=D1,
        K2=K2,
        D2=D2,
        R=R,
        T=T,
        E=E,
        F=F,
        R1=R1,
        R2=R2,
        P1_rect=P1_rect,
        P2_rect=P2_rect,
        P1_norm=P1_norm,
        P2_norm=P2_norm,
        Q=Q,
        image_size=np.array(image_size, dtype=np.int32),
        rms_l=rms_l,
        rms_r=rms_r,
        rms_stereo=rms_stereo,
        baseline_m=baseline_m,
        left_src=str(left_src),
        right_src=str(right_src),
        **({"sbs_src": sbs_src, "sbs_swap": sbs_swap} if sbs_src is not None else {}),
    )

    print(f"  双目联合重投影误差 RMS = {rms_stereo:.3f} px（< 1.0 px 为优，< 1.5 px 可用）")
    print(f"  标定基线间距 Baseline  = {baseline_m * 100:.2f} cm（请核对是否与你实测的两台手机间距接近）")
    print(f"标定参数已保存至: {out_path}\n")


def main():
    parser = argparse.ArgumentParser(description="棋盘格双目标定（拼接帧设备或独立左右视频源）")
    parser.add_argument("--left", type=str, default="http://192.168.1.100:4747/video", help="左相机 URL 或索引")
    parser.add_argument("--right", type=str, default="http://192.168.1.102:4747/video", help="右相机 URL 或索引")
    parser.add_argument("--swap", action="store_true", help="对调左右相机地址")
    parser.add_argument("--sbs", help="左右拼接画面的相机索引或 URL")
    parser.add_argument("--eye-size", type=parse_eye_size, help="拼接帧的单眼分辨率，例如 2000x1200")
    parser.add_argument("--cols", type=int, default=9, help="棋盘格内角点列数（默认 9）")
    parser.add_argument("--rows", type=int, default=6, help="棋盘格内角点行数（默认 6）")
    parser.add_argument("--square-mm", type=float, default=25.0, help="单个方格实际边长（毫米，请用尺子实测）")
    parser.add_argument("--out", type=str, default="stereo_calib.npz", help="输出标定文件路径")
    args = parser.parse_args()
    if (args.sbs is None) != (args.eye_size is None):
        parser.error("--sbs 和 --eye-size 需要一起使用")
    if min(args.cols, args.rows) < 3 or not np.isfinite(args.square_mm) or args.square_mm <= 0:
        parser.error("棋盘格需要至少 3x3 个内角点，实测格长须为正数")

    left_url, right_url = (args.right, args.left) if args.swap else (args.left, args.right)
    pattern_size = (args.cols, args.rows)
    square_m = args.square_mm / 1000.0
    objp = np.zeros((args.cols * args.rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0 : args.cols, 0 : args.rows].T.reshape(-1, 2) * square_m

    with StereoFrameReader("CALIB", left=left_url, right=right_url, sbs=args.sbs,
                           eye_size=args.eye_size, swap=args.swap) as reader:
        print("连接成功！按 [空格] 采集当前帧，采满 15~20 组后按 [S] 计算并保存，按 [Q] 退出。")
        calibrate_frames(reader, args, pattern_size, objp, left_url, right_url)


def calibrate_frames(reader, args, pattern_size, objp, left_url, right_url):
    obj_points, img_points_l, img_points_r = [], [], []
    flash_until = 0.0
    last_capture = 0.0
    title = "Stereo Calibration (LEFT | RIGHT)"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    try:
        while True:
            frames = reader.read()
            if frames is None:
                if cv2.waitKey(20) & 0xFF in (ord("q"), ord("Q"), 27):
                    break
                time.sleep(.01)
                continue
            frame_l, frame_r, timestamp = frames

            if frame_r.shape[:2] != frame_l.shape[:2]:
                frame_r = cv2.resize(frame_r, (frame_l.shape[1], frame_l.shape[0]))
            image_size = (frame_l.shape[1], frame_l.shape[0])

            gray_l = cv2.cvtColor(frame_l, cv2.COLOR_BGR2GRAY)
            gray_r = cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY)

            small_l = cv2.resize(gray_l, (0, 0), fx=0.5, fy=0.5)
            small_r = cv2.resize(gray_r, (0, 0), fx=0.5, fy=0.5)
            ok_l, c_l_s = cv2.findChessboardCorners(
                small_l, pattern_size, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FAST_CHECK
            )
            ok_r, c_r_s = cv2.findChessboardCorners(
                small_r, pattern_size, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FAST_CHECK
            )

            vis_l, vis_r = frame_l.copy(), frame_r.copy()
            if ok_l:
                cv2.drawChessboardCorners(vis_l, pattern_size, c_l_s * 2.0, ok_l)
            if ok_r:
                cv2.drawChessboardCorners(vis_r, pattern_size, c_r_s * 2.0, ok_r)

            both_ok = bool(ok_l and ok_r)
            status_color = (60, 230, 80) if both_ok else (60, 140, 255)

            combined = np.hstack([vis_l, vis_r])
            disp_w = min(1440, combined.shape[1])
            scale = disp_w / combined.shape[1]
            disp = cv2.resize(combined, (disp_w, int(combined.shape[0] * scale)))

            if time.monotonic() < flash_until:
                cv2.rectangle(disp, (0, 0), (disp.shape[1] - 1, disp.shape[0] - 1), (80, 255, 120), 10)

            cv2.rectangle(disp, (10, 10), (760, 74), (20, 20, 20), -1)
            cv2.putText(
                disp,
                f"Pairs: {len(obj_points):2d} | Board: {'READY (SPACE)' if both_ok else 'SEARCHING'}",
                (20, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                status_color,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                disp,
                "[SPACE] Capture   [S] Calibrate & Save   [Q] Quit",
                (20, 64),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(title, disp)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord(" "), ord("c")):
                if timestamp <= last_capture:
                    continue
                f_l, corners_l = find_corners(gray_l, pattern_size)
                f_r, corners_r = find_corners(gray_r, pattern_size)
                if f_l and f_r:
                    if args.sbs is not None:
                        l_along_row = corners_l[args.cols - 1] - corners_l[0]
                        r_along_row = corners_r[args.cols - 1] - corners_r[0]
                        if np.vdot(l_along_row, r_along_row) < 0:
                            corners_r = corners_r[::-1].copy()
                    obj_points.append(objp)
                    img_points_l.append(corners_l)
                    img_points_r.append(corners_r)
                    last_capture = timestamp
                    flash_until = time.monotonic() + 0.25
                    print(f"已采集第 {len(obj_points)} 组棋盘格")
                else:
                    print("当前帧未能同时在左右视图精确定位全部角点，请调整角度后重试。")
            elif key in (ord("s"), ord("S")):
                if len(obj_points) < 8:
                    print(f"当前仅采集 {len(obj_points)} 组，建议至少采集 12~20 组再标定。")
                else:
                    run_stereo_calibration(
                        obj_points,
                        img_points_l,
                        img_points_r,
                        image_size,
                        args.out,
                        left_url,
                        right_url,
                        sbs_src=args.sbs,
                        sbs_swap=args.swap,
                    )
                    break
            elif key in (ord("q"), ord("Q"), 27):
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
