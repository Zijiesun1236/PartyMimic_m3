"""Closed-chain ankle coordinates for Daisy. Lengths below are in millimetres.

Each motor output shaft carries a 22 mm crank. A rod from its tip
to the foot constrains pitch/roll. IK selects the assembly containing zero.
"""
from functools import lru_cache
import math
from pathlib import Path

import numpy as np
import torch

from .motions import GMR_JOINT_NAMES

ASSETS = Path(__file__).resolve().parents[3] / "assets/mini3"
MOTOR_LIMIT = math.radians(50)
ROLL_LIMIT = 0.4


def _geometry(pitch, roll, side, motor):
    """Foot anchor in shank frame relative to the pitch pivot, and shaft geometry."""
    sign = 1 if motor == "l" else -1
    short = (side == "left") == (motor == "l")
    height, rod = (89., 89.451) if short else (148., 148.271)
    x = 26 * pitch.cos() + sign * 14 * roll.sin() * pitch.sin()
    y = sign * 14 * roll.cos()
    z = -26 * pitch.sin() + sign * 14 * roll.sin() * pitch.cos()
    return x, y, z, height, rod, sign


def _shaft(pitch, roll, side, motor, pitch_vel=None, roll_vel=None):
    x, y, z, height, rod, sign = _geometry(pitch, roll, side, motor)
    dx, dz = x - 30.05, z - height
    crank = sign * 22.
    # Intersect the rod-length sphere with the shaft's crank circle.
    c = (dx.square() + y.square() + dz.square() + crank**2 - rod**2) / (2 * crank)
    angle = torch.atan2(y, -dz) - torch.asin((c / torch.hypot(y, dz)).clamp(-1, 1))
    if pitch_vel is None:
        return angle
    # Differentiate constant rod length to initialize tangent shaft velocity.
    dy_roll = -sign * 14 * roll.sin()
    x_dot = z * pitch_vel + y * pitch.sin() * roll_vel
    y_dot = dy_roll * roll_vel
    z_dot = -x * pitch_vel + y * pitch.cos() * roll_vel
    dy_tip, dz_tip = y - crank * angle.cos(), dz - crank * angle.sin()
    shaft_vel = ((dx * x_dot + dy_tip * y_dot + dz_tip * z_dot)
                 / (crank * (-dy_tip * angle.sin() + dz_tip * angle.cos())))
    return angle, shaft_vel


def _project_output(pitch, roll, side):
    """Clamp roll and compute attainable pitch interval from the four shaft stops."""
    roll = roll.clamp(-ROLL_LIMIT, ROLL_LIMIT)
    low, high = [], []
    for motor in ("l", "r"):
        # At a shaft stop the rod tip is fixed, and foot pitch rotates the
        # anchor in the sagittal plane around y. Solve the rod-length equation.
        _, y, z, height, rod, sign = _geometry(torch.zeros_like(roll), roll, side, motor)
        lims = []
        tx, ty = 30.05, sign * 22 * math.cos(MOTOR_LIMIT)
        for stop in (-MOTOR_LIMIT, MOTOR_LIMIT):
            tz = height + sign * 22 * math.sin(stop)
            a, b = 26 * tx + tz * z, tx * z - 26 * tz
            c = (tx**2 + ty**2 + tz**2 + 26**2 + 14**2 - rod**2) / 2 - ty * y
            lims.append(torch.atan2(a, -b) - torch.asin((c / torch.hypot(a, b)).clamp(-1, 1)))
        low.append(torch.minimum(*lims))
        high.append(torch.maximum(*lims))
    return pitch.clamp(min=torch.maximum(*low), max=torch.minimum(*high)), roll


def joint_targets(q: torch.Tensor) -> torch.Tensor:
    """21 anatomical angles -> 21 motor angles in MJCF command order (e.g. default pose)."""
    result = q.clone()
    for side in ("left", "right"):
        i = GMR_JOINT_NAMES.index(f"{side}_ankle_pitch_joint")
        p, r = _project_output(q[..., i], q[..., i + 1], side)
        for k, motor in enumerate(("l", "r")):
            result[..., i + k] = _shaft(p, r, side, motor)
    return result


def expand_state(q: torch.Tensor, qd: torch.Tensor, joint_names):
    """Complete physical coordinates for a reference or reset from 21 anatomical joints.

    An unreachable ankle pair is projected before solving closure. Its angular
    velocity is set to zero so the reset does not drive through a physical stop.
    """
    pos = dict(zip(GMR_JOINT_NAMES, q.unbind(-1), strict=True))
    vel = dict(zip(GMR_JOINT_NAMES, qd.unbind(-1), strict=True))
    for side in ("left", "right"):
        p_name, r_name = (f"{side}_ankle_{axis}_joint" for axis in ("pitch", "roll"))
        p, r = _project_output(pos[p_name], pos[r_name], side)
        clipped = (p != pos[p_name]) | (r != pos[r_name])
        pos[p_name], pos[r_name] = p, r
        vel[p_name] = vel[p_name].masked_fill(clipped, 0)
        vel[r_name] = vel[r_name].masked_fill(clipped, 0)
        for motor in ("l", "r"):
            name = f"{side}_ankle_motor_{motor}_joint"
            pos[name], vel[name] = _shaft(p, r, side, motor, vel[p_name], vel[r_name])
    return (torch.stack([pos[n] for n in joint_names], -1),
            torch.stack([vel[n] for n in joint_names], -1))


@lru_cache(maxsize=8)
def _workspace(device, dtype):
    radii = np.loadtxt(ASSETS / "motor_workspace.csv")
    theta = np.arange(len(radii)) * (2 * math.pi / len(radii)) - math.pi
    polygon = radii[:, None] * np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    edges = np.roll(polygon, -1, axis=0) - polygon
    normals = np.stack((edges[:, 1], -edges[:, 0]), axis=-1)
    scales = (polygon * normals).sum(axis=-1)
    centre = [2.0148333751301983e-05, 1.7361654307990193e-05]
    return (torch.as_tensor(normals / scales[:, None], device=device, dtype=dtype),
            torch.tensor(centre, device=device, dtype=dtype))


def project_motor_targets(target: torch.Tensor) -> torch.Tensor:
    """RZ's 512-sector, 0.999-inset motor-pair target filter. No online IK."""
    planes, centre = _workspace(target.device, target.dtype)
    result = target.clone()
    for side in ("left", "right"):
        i = GMR_JOINT_NAMES.index(f"{side}_ankle_pitch_joint")
        motor_pair = target[..., i:i + 2]
        canonical = motor_pair if side == "left" else -motor_pair.flip((-1,))
        delta = canonical - centre
        theta = torch.atan2(delta[..., 1], delta[..., 0])
        sector = ((theta + math.pi) * (len(planes) / (2 * math.pi))).floor().long() % len(planes)
        scale = (planes[sector] * delta).sum(dim=-1, keepdim=True).clamp_min(1)
        bounded = centre + delta / scale
        projected = torch.where(scale > 1, bounded, canonical)
        result[..., i:i + 2] = projected if side == "left" else -projected.flip((-1,))
    return result
