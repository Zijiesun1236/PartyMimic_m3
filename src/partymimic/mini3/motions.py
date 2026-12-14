"""Trusted Mini3 GMR clips use XYZW quaternions and the Daisy Shell MJCF joint order."""

import pickle

import numpy as np


# Both orderings are defined by mini3_lab/robolab/scripts/tools/retarget/config/mini3.yaml.
GMR_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_pitch_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_pitch_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint", "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_pitch_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_pitch_joint",
)
LAB_JOINT_NAMES = (
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_knee_pitch_joint", "right_knee_pitch_joint", "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint", "left_elbow_pitch_joint", "right_elbow_pitch_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
)


def load_gmr(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return base xyz, base WXYZ, MJCF-order joint angles and native fps for MotionLib."""
    with open(path, "rb") as stream:
        clip = pickle.load(stream)
    if not isinstance(clip, dict) or not {"root_pos", "root_rot", "dof_pos", "fps"} <= clip.keys():
        raise ValueError(f"{path}: expected a Mini3 GMR motion dictionary")
    if "loop_mode" in clip or "key_body_pos" in clip:
        raise ValueError(f"{path}: Isaac Lab motion order detected; supply the original GMR PKL")
    pos = np.asarray(clip["root_pos"], dtype=np.float32)
    if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] < 2:
        raise ValueError(f"{path}: expected at least two root XYZ frames, got {pos.shape}")
    frames = len(pos)
    quat = np.asarray(clip["root_rot"], dtype=np.float32)
    joints = np.asarray(clip["dof_pos"], dtype=np.float32)
    if quat.shape != (frames, 4) or joints.shape != (frames, len(GMR_JOINT_NAMES)):
        raise ValueError(f"{path}: expected {frames} XYZW and 21-DOF frames, got {quat.shape} and {joints.shape}")
    if not all(np.isfinite(x).all() for x in (pos, quat, joints)):
        raise ValueError(f"{path}: non-finite reference pose")
    norm = np.linalg.norm(quat, axis=1, keepdims=True)
    if not np.allclose(norm, 1, atol=0.01):
        raise ValueError(f"{path}: root rotations must be unit quaternions")
    fps = float(np.asarray(clip["fps"]).item())
    if not np.isfinite(fps) or fps <= 0 or (frames - 1) / fps < 0.02:
        raise ValueError(f"{path}: invalid fps or duration for a 50 Hz controller")
    return pos, (quat / norm)[:, [3, 0, 1, 2]], joints, fps
