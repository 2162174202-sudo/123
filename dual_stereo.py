"""Geometry shared by fixed front/side stereo calibration and live control."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class ArmObservation:
    timestamp: float
    relative: np.ndarray
    wrist_depth: float


def triangulate_point(pt_l_px, pt_r_px, K1, D1, K2, D2, P1_norm, P2_norm):
    """Reconstruct a metric point in the left eye of a calibrated stereo pair."""
    u1 = cv2.undistortPoints(np.asarray(pt_l_px, dtype=float).reshape(1, 1, 2), K1, D1).reshape(2)
    u2 = cv2.undistortPoints(np.asarray(pt_r_px, dtype=float).reshape(1, 1, 2), K2, D2).reshape(2)
    if not np.isfinite([u1, u2]).all():
        return None

    # The extrinsics map the left camera to the right camera.
    ray1 = np.r_[u1, 1.]
    ray2 = P2_norm[:, :3].T @ np.r_[u2, 1.]
    sine = np.linalg.norm(np.cross(ray1, ray2)) / (np.linalg.norm(ray1) * np.linalg.norm(ray2))
    if sine < np.sin(np.deg2rad(.75)):
        return None

    homogeneous = cv2.triangulatePoints(P1_norm, P2_norm, u1[:, None], u2[:, None])[:, 0]
    if abs(homogeneous[3]) < 1e-8:
        return None
    point = homogeneous[:3] / homogeneous[3]
    if not np.isfinite(point).all() or not .20 <= point[2] <= 3.0:
        return None

    for undistorted, camera, projection in ((u1, K1, P1_norm), (u2, K2, P2_norm)):
        projected = projection @ np.r_[point, 1.]
        if projected[2] <= 0.0:
            return None
        # Compare in the undistorted image, using focal length to express the error in pixels.
        residual = camera[:2, :2] @ (projected[:2] / projected[2] - undistorted)
        if np.linalg.norm(residual) > 5.0:
            return None
    return point


def reconstruct_arm(left, right, calibration, shoulder_index, wrist_index, timestamp):
    if left is None or right is None:
        return None
    width, height = calibration["image_size"]
    geometry = [calibration[key] for key in ("K1", "D1", "K2", "D2", "P1_norm", "P2_norm")]
    arm = []
    for index in (shoulder_index, wrist_index):
        l_point, r_point = left[index], right[index]
        if min(l_point.visibility, r_point.visibility) < .45:
            return None
        coordinates = np.array([[l_point.x, l_point.y], [r_point.x, r_point.y]])
        if not np.isfinite(coordinates).all() or np.any((coordinates < 0) | (coordinates > 1)):
            return None
        pixel_left, pixel_right = coordinates * [width, height]
        point = triangulate_point(pixel_left, pixel_right, *geometry)
        if point is None:
            return None
        arm.append(point)
    return ArmObservation(timestamp, arm[1] - arm[0], float(arm[1][2]))


def fuse_arm_observations(front, side, side_to_front, max_skew_s):
    """Fuse shoulder-relative vectors in front-camera axes."""
    if side is None:
        return (None, "WAIT") if front is None else (front.relative, "FRONT")
    # Both observations already subtract the shoulder, so the translation cancels.
    side_relative = side_to_front @ side.relative
    if front is None:
        return side_relative, "SIDE"
    if abs(front.timestamp - side.timestamp) > max_skew_s:
        if front.timestamp > side.timestamp:
            return front.relative, "FRONT"
        return side_relative, "SIDE"
    if np.linalg.norm(front.relative - side_relative) > .18:
        return None, "DISAGREE"

    # Stereo depth is noisier than in-plane motion. Rotate the side precision into the front frame.
    precision = np.diag([1., 1., .10])
    side_precision = side_to_front @ precision @ side_to_front.T
    relative = np.linalg.solve(precision + side_precision, precision @ front.relative + side_precision @ side_relative)
    return relative, "FRONT+SIDE"


def map_arm_target(relative, neutral, home, minimum, maximum, scale):
    x, y, z = relative - neutral
    return np.clip(home + scale * np.array([-z, x, -y]), minimum, maximum)


def estimate_side_to_front(board, samples, front_calib, side_calib):
    """Fit the fixed transform from multiple positions of a shared planar board."""
    if len(samples) < 8:
        raise ValueError("至少采集 8 组棋盘格，请变化棋盘的位置和倾斜角度。")
    candidates = []
    for front_corners, side_corners in samples:
        front_pose = _board_pose(board, front_corners, front_calib)
        choices = []
        if front_pose is not None:
            front_rotation, front_translation = front_pose
            for ordered_side in (side_corners, side_corners[::-1].copy()):
                side_pose = _board_pose(board, ordered_side, side_calib)
                if side_pose is not None:
                    side_rotation, side_translation = side_pose
                    rotation = side_rotation @ front_rotation.T
                    translation = side_translation - rotation @ front_translation
                    choices.append((rotation, translation, ordered_side))
        candidates.append(choices)

    # The correct corner order yields a consistent rig transform across board poses.
    # The 180-degree alternative changes as the board is moved and tilted.
    def supporting_samples(seed):
        matches = []
        for sample_id, choices in enumerate(candidates):
            errors = [_transform_distance(seed, candidate) for candidate in choices]
            if errors and min(errors) <= 1.0:
                matches.append((sample_id, choices[int(np.argmin(errors))]))
        return matches

    fits = [(choice, supporting_samples(choice)) for choices in candidates for choice in choices]
    if not fits:
        raise ValueError("棋盘外参求解失败，请检查角点覆盖和单组双目标定。")
    seed, inliers = max(fits, key=lambda fit: len(fit[1]))
    required = max(6, int(np.ceil(.75 * len(samples))))
    if len(inliers) < required:
        raise ValueError("棋盘格样本的外参不一致。请保持相机固定，并在棋盘静止时重新采集。")
    if any(len(matches) >= required and _transform_distance(seed, candidate) > 2.0 for candidate, matches in fits):
        raise ValueError("棋盘格角点方向有歧义，请增加不同位置和倾斜角度的样本。")

    used_candidates = [candidate for _, candidate in inliers]
    # Joint refinement with each camera's calibrated intrinsics and the resolved corner orders.
    rms, _, _, _, _, rotation, translation, _, _ = cv2.stereoCalibrate(
        [np.asarray(board, dtype=np.float32)] * len(inliers),
        [np.asarray(samples[i][0], dtype=np.float32) for i, _ in inliers],
        [np.asarray(candidate[2], dtype=np.float32) for candidate in used_candidates],
        front_calib["K1"], front_calib["D1"], side_calib["K1"], side_calib["D1"], (0, 0),
        flags=cv2.CALIB_FIX_INTRINSIC,
    )
    if not np.isfinite(rms) or rms > 3.0:
        raise ValueError(f"跨相机重投影误差为 {rms:.2f} px，请检查标定板和样本。")
    return rotation.T, -rotation.T @ translation.reshape(3), float(rms), len(inliers)


def _board_pose(board, corners, calibration):
    success, rotation_vector, translation = cv2.solvePnP(
        board, corners, calibration["K1"], calibration["D1"], flags=cv2.SOLVEPNP_ITERATIVE
    )
    if success and translation[2, 0] > 0:
        return cv2.Rodrigues(rotation_vector)[0], translation.reshape(3)
    return None


def _transform_distance(first, second):
    rotation, translation, _ = first
    other_rotation, other_translation, _ = second
    cosine = (np.trace(rotation @ other_rotation.T) - 1.0) / 2.0
    angle = np.arccos(np.clip(cosine, -1., 1.))
    return max(angle / np.deg2rad(4.), np.linalg.norm(translation - other_translation) / .06)


def calibration_fingerprint(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def load_side_rotation(rig_path, front_path, side_path):
    with np.load(rig_path, allow_pickle=False) as calibration:
        for key, path in (("front_sha256", front_path), ("side_sha256", side_path)):
            if str(calibration[key]) != calibration_fingerprint(path):
                raise ValueError("双目组的标定文件已变更或选反，请使用配套文件或重新标定组间外参。")
        rotation = calibration["side_to_front_R"]
    if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1.0)):
        raise ValueError("组间标定文件中的旋转矩阵无效。")
    return rotation
