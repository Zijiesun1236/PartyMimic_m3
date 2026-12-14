"""Mini3 actor I/O for motion tracking and velocity-command walking at 50 Hz."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from ..networks import mlp, run_mlp
from ..rotations import mv3
from .motions import LAB_JOINT_NAMES


TASK_HISTORY = {"mimic": 5, "walk": 10}
FRAME_WIDTH = {"mimic": 111, "walk": 72}
MIMIC_TERMS = (42, 3, 3, 21, 21, 21)
LAB_CONTROL_NAMES = tuple(
    name.replace("ankle_pitch", "ankle_motor_l").replace("ankle_roll", "ankle_motor_r")
    for name in LAB_JOINT_NAMES
)


def lab_order(joint_names: Sequence[str], device=None) -> torch.Tensor:
    """Indices selecting the anatomical MJCF slots in Isaac Lab policy order."""
    if len(joint_names) != len(LAB_JOINT_NAMES) or set(joint_names) != set(LAB_JOINT_NAMES):
        raise ValueError("Expected the 21 named anatomical Mini3 joints exactly once")
    return torch.tensor([joint_names.index(name) for name in LAB_JOINT_NAMES], device=device)


def observation_frame(task, S, previous_action, command, default_pos, lab_indices, imu=None):
    """Build one raw actor frame for each state (arbitrary leading dimensions).

    S[4:6], default_pos and previous_action have MJCF slot order. The four ankle
    feedback/target slots carry motor shaft values. Mimic's 42-element command
    contains anatomical reference q and dq in MJCF order; walk takes vx, vy, wz.
    Optional imu supplies the delayed body gyro and projected gravity together.
    """
    _, R, _, w, q, dq = S
    if imu is None:
        gyro = mv3(R.transpose(-1, -2), w)
        gravity = -R[..., 2, :]
    else:
        gyro, gravity = imu.split(3, dim=-1)
    q_rel = (q - default_pos).index_select(-1, lab_indices)
    dq = dq.index_select(-1, lab_indices)
    action = previous_action.index_select(-1, lab_indices)
    if task == "mimic":
        ref_q, ref_dq = command.split(len(LAB_JOINT_NAMES), dim=-1)
        return torch.cat((ref_q.index_select(-1, lab_indices), ref_dq.index_select(-1, lab_indices),
                          gyro, gravity, q_rel, 0.1 * dq, action), dim=-1)
    if task == "walk":
        return torch.cat((gyro, gravity, command, q_rel, dq, action), dim=-1)
    raise ValueError(f"Unknown Mini3 task {task!r}")


def pack_history(task: str, history: torch.Tensor) -> torch.Tensor:
    """Pack (..., history, frame) with the oldest sample first within each history."""
    expected = (TASK_HISTORY[task], FRAME_WIDTH[task])
    if history.shape[-2:] != expected:
        raise ValueError(f"{task} expects trailing shape {expected}, got {history.shape[-2:]}")
    if task == "walk":
        return history.flatten(-2).clamp(-100.0, 100.0)
    # Manager-based observations flatten each term's entire history separately.
    return torch.cat([term.flatten(-2) for term in history.split(MIMIC_TERMS, dim=-1)], dim=-1)


class Mini3Actor(nn.Module):
    """Deployment actor. Both input and raw output follow Isaac Lab slot order."""

    def __init__(self, task: str):
        super().__init__()
        self.net = mlp(TASK_HISTORY[task] * FRAME_WIDTH[task], [512, 256, 128], len(LAB_JOINT_NAMES))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.net, obs)


class Mini3Policy(nn.Module):
    """Training adapter. History already includes the reference or velocity command."""

    def __init__(self, task: str, joint_names: Sequence[str]):
        super().__init__()
        self.task = task
        self.actor = Mini3Actor(task)
        self.register_buffer("mj_from_lab", lab_order(joint_names).argsort(), persistent=False)

    def forward(self, obs_hist: torch.Tensor, goal=None, z=None) -> torch.Tensor:
        raw = self.actor(pack_history(self.task, obs_hist)).index_select(-1, self.mj_from_lab)
        return raw.clamp(-100.0, 100.0) if self.task == "walk" else raw


def fit_reference(policy: Mini3Policy, mdp, scale, steps: int):
    """Initialize mimic's existing MLP to follow the demonstration's next shaft pose.

    The Lab actor has no additive reference path. Fit its command channels
    before RL so the first simulated targets are close to the prone posture.
    Proprioception starts at zero weight and is trainable throughout RL.
    """
    m, net = mdp.motion, policy.actor.net
    device = mdp.commands.device
    width = MIMIC_TERMS[0] * TASK_HISTORY["mimic"]
    with torch.no_grad():
        net[0].weight[:, width:].zero_()
        ref = torch.cat([x.index_select(-1, mdp.lab) for x in mdp.commands.chunk(2, dim=-1)], -1)
        target = ((m.q.index_select(-1, mdp.motors) - mdp.motor_default) / scale).index_select(-1, mdp.lab)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    offsets = torch.arange(1 - TASK_HISTORY["mimic"], 1, device=device)
    for _ in range(steps):
        f = torch.randint(m.num_frames, (512,), device=device)
        clip = m.clip_id[f]
        # Include truncated histories from resets to arbitrary reference frames.
        age = torch.randint(0, 20, f.shape, device=device)
        start = torch.maximum(m.clip_start[clip], f - age)
        hist = torch.maximum(f[:, None] + offsets, start[:, None])
        obs = nn.functional.pad(ref[hist].flatten(1), (0, net[0].in_features - width))
        nxt = torch.minimum(f + 1, m.clip_end[clip])
        loss = (net(obs) - target[nxt]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    opt.zero_grad(set_to_none=True)
    return loss.detach().sqrt().item()
