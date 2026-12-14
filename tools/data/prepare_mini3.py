"""Prepare Mini3 motion libraries from a mini3_lab checkout.

PYTHONPATH=src python tools/data/prepare_mini3.py --mini3-lab ../mini3_lab --stage-get-up
"""

import argparse
import pickle
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from partymimic.mini3.motions import GMR_JOINT_NAMES, LAB_JOINT_NAMES, load_gmr


WALK_CLIPS = (
    "mini3_0007_Walking001_stageii", "side_step_left", "side_step_right", "stand_to_walk_backwards",
    "stand_turn_left_45", "stand_turn_left_90", "stand_turn_left_135", "stand_turn_right_45", "stand_turn_right_90",
)


def write_gmr(path, pos, quat_wxyz, joints, fps):
    path.parent.mkdir(parents=True, exist_ok=True)
    clip = dict(root_pos=pos, root_rot=quat_wxyz[:, [1, 2, 3, 0]], dof_pos=joints, fps=fps,
                local_body_pos=None, link_body_list=None)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as out:
        tmp = Path(out.name)
    try:
        with tmp.open("wb") as out:
            pickle.dump(clip, out, protocol=4)
        load_gmr(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def joint_limits(mjcf):
    joints = ET.parse(mjcf).findall(".//worldbody//joint")
    if tuple(j.get("name") for j in joints) != GMR_JOINT_NAMES:
        raise ValueError(f"{mjcf}: GMR joint order mismatch")
    return np.array([list(map(float, j.attrib["range"].split())) for j in joints], dtype=np.float32).T


def staged_get_up(source, reference, output):
    from scipy.spatial.transform import Rotation, Slerp

    # This Lab export has the standing target and timing but its recovery uses
    # older joint limits. Use the requested GMR clip for the full rising phase.
    with np.load(reference, allow_pickle=False) as clip:
        lab_pos = clip["body_pos_w"][:, 0, :]
        lab_quat = clip["body_quat_w"][:, 0, :]
        lab_q = clip["joint_pos"][:, [LAB_JOINT_NAMES.index(n) for n in GMR_JOINT_NAMES]]
        fps = float(clip["fps"].item())
    pos, quat, joints, src_fps = source
    if (fps != 50 or not np.allclose(lab_pos[0], pos[1], atol=1e-4)
            or abs(float(lab_quat[0] @ quat[1])) < 0.9999 or not np.allclose(lab_q[0], joints[1], atol=1e-4)
            or not np.allclose(lab_pos[-1], pos[-1], atol=1e-3)):
        raise ValueError(f"{reference}: cannot align the staged Lab motion with get_up_front.pkl")
    # Interpolate the GMR poses just as MotionLib does. The following smoothstep
    # changes the joint pose and removes tilt; the root holds its final XYZ and yaw.
    sample = np.arange(int((len(pos) - 1) * fps / src_fps) + 1) * src_fps / fps
    low = np.minimum(sample.astype(int), len(pos) - 2)
    alpha = (sample - low)[:, None]
    def resample(v):
        return (1 - alpha) * v[low] + alpha * v[low + 1]

    rotations = Rotation.from_quat(quat[:, [1, 2, 3, 0]])
    moving_quat = Slerp(np.arange(len(pos)), rotations)(sample).as_quat()
    n_transition = len(lab_q) - len(sample)
    n_hold = int(15 * fps) + 1 - len(lab_q)
    if n_transition < 1 or n_hold < 1:
        raise ValueError(f"{reference}: invalid standing transition or hold duration")
    t = np.arange(1, n_transition + 1) / n_transition
    blend = t * t * (3 - 2 * t)
    r = rotations[-1].as_matrix()
    yaw = Rotation.from_rotvec([0, 0, np.arctan2(r[1, 0], r[0, 0])])
    end_quat = Slerp([0, 1], Rotation.concatenate([rotations[-1], yaw]))(blend).as_quat()
    end_q = joints[-1] + blend[:, None] * (lab_q[-1] - joints[-1])
    staged = [
        np.concatenate((resample(pos), np.repeat(pos[-1:], n_transition, axis=0))),
        np.concatenate((moving_quat, end_quat))[:, [3, 0, 1, 2]],
        np.concatenate((resample(joints), end_q)),
    ]
    padded = [np.concatenate((v, np.repeat(v[-1:], n_hold, axis=0))).astype(np.float32) for v in staged]
    write_gmr(output, *padded, fps)
    print(f"{output}: {len(sample)} source frames + {n_transition} transition + {n_hold} standing at {fps:g} Hz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mini3-lab", type=Path, required=True, help="path to the source mini3_lab checkout")
    parser.add_argument("--out", type=Path, default=Path("data/motions"), help="parent of the motion directories")
    parser.add_argument("--stage-get-up", action="store_true", help="also prepare the 15 s Mini3-Lab get-up/stand task")
    args = parser.parse_args()
    data = args.mini3_lab / "robolab" / "data"
    motions = data / "motions"
    lo, hi = joint_limits(data / "robots/roboparty/mini3_daisy_shell/mjcf/mini3.xml")
    get_up = motions / "mini3_get_up_gmr/get_up_front.pkl"
    source = load_gmr(get_up)
    dst = args.out / "mini3_get_up" / get_up.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(get_up, dst)
    print(f"{dst}: original {len(source[0])} frames at {source[3]:g} Hz")
    if args.stage_get_up:
        staged_get_up(source, motions / "mini3_get_up_lab/get_up_front.npz",
                      args.out / "mini3_get_up_staged/get_up_front.pkl")
    for name in WALK_CLIPS:
        pos, quat, joints, fps = load_gmr(motions / "mini3_v3_gmr" / f"{name}.pkl")
        # Walking references were retargeted with older limits. Keep root motion and
        # command velocities intact and project only infeasible angles to the Daisy limits.
        bounded = joints.clip(lo, hi)
        output = args.out / "mini3_walk" / f"{name}.pkl"
        write_gmr(output, pos, quat, bounded, fps)
        print(f"{output}: {len(pos)} frames; largest joint-limit correction {abs(bounded-joints).max():.4f} rad")


if __name__ == "__main__":
    main()
