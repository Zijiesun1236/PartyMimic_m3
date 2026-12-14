"""Mini3 tasks use 25 physical hinges, 21 motor commands and 21 motion channels."""
from __future__ import annotations

import math

import numpy as np
import torch

from ..env import TrackingSim
from ..mdp import MDP, RewardCfg, MAX_STEP_REWARD
from ..motion import MotionLib, CONTROL_DT
from ..rotations import mv3, quat_to_mat, yaw_mat
from .actor import FRAME_WIDTH, lab_order, observation_frame
from .ankle import project_motor_targets
from .config import Mini3WalkCfg
from .mini3_constants import CONTROL_NAMES, JOINT_NAMES, PHYSICAL_NAMES, default_joint_positions


def standing_trial(kin, device):
    """Five seconds from rest without initial velocities or poses from the demonstrations."""
    def standing_pose(_):
        n = round(5 / CONTROL_DT) + 1
        pose = default_joint_positions("walk")
        return (np.tile([0., 0., .461], (n, 1)), np.tile([1., 0., 0., 0.], (n, 1)),
                np.tile([pose[name] for name in JOINT_NAMES], (n, 1)), 1 / CONTROL_DT)

    return MotionLib(["standing_start"], kin, device, standing_pose)


class Mini3Sim(TrackingSim):
    def __init__(self, *args, **kwargs):
        # The pinned MuJoCo Warp 3.11 allocator has no model option for
        # this scratch buffer. 24 edges overflowed on Daisy self contacts.
        # Only the CUDA graphs built for this scene retain the larger buffer.
        from mujoco_warp._src import collision_convex

        edges = collision_convex.MJ_MAX_EPAHORIZON
        try:
            collision_convex.MJ_MAX_EPAHORIZON = max(64, edges)
            super().__init__(*args, **kwargs)
        finally:
            collision_convex.MJ_MAX_EPAHORIZON = edges
        self.set_act_lag(*self.spec.env.action_lag)
        capacity = math.ceil(self.spec.env.imu_delay_s[1] / self.physics_dt) + 2
        self.imu = torch.zeros(self.N, capacity, 6, device=self.device)
        self.delay = torch.zeros(self.N, 1, device=self.device)
        self.rows = torch.arange(self.N, device=self.device)

    def record_substep(self, k):
        if not self.randomize:
            return
        if k == 0:
            # A fixed shift per policy tick keeps the same addresses across
            # CUDA graph replays. Most recent sample lives in the last slot.
            self.imu[:, :-self.decimation].copy_(self.imu[:, self.decimation:].clone())
        idx = self.robot.indexing
        q = self.sim.data.qpos[:, idx.free_joint_q_adr][:, 3:7]
        gyro = self.sim.data.qvel[:, idx.free_joint_v_adr][:, 3:6]
        self.imu[:, k - self.decimation] = torch.cat((gyro, -quat_to_mat(q)[:, 2]), -1)

    def observe(self):
        if not self.randomize:
            return super().observe()
        state = self.state()
        fresh = (self.ep_step == 0).unsqueeze(-1)
        current = self.mdp.imu_frame(state)
        self.imu.copy_(torch.where(fresh[:, :, None], current[:, None], self.imu))
        sampled = torch.empty_like(self.delay).uniform_(*self.spec.env.imu_delay_s)
        self.delay.copy_(torch.where(fresh, sampled, self.delay))
        ticks = self.delay / self.physics_dt
        newer = -1 - ticks[:, 0].long()
        delayed = torch.lerp(self.imu[self.rows, newer], self.imu[self.rows, newer - 1], ticks.frac())
        self._obs_state = torch.cat((self.imu[:, -1 - self.decimation], self.delay), -1)
        raw = self.mdp.obs(state, self.a_prev, self.xi, self.f, delayed)
        self._obs = self.mdp.add_noise(raw)
        return self._obs

    def sample_frames(self, n, gate=None):
        frames, bins = super().sample_frames(n, gate)
        if self.spec.env.start_from_first:
            first = self.motion.clip_start[self.motion.clip_id[frames]]
            start = torch.rand(n, device=self.device) < self.spec.env.start_from_first
            frames = torch.where(start, first, frames)
            bins = self.motion.frame_bin[frames]
        return frames, bins

    def reset_state(self, frames):
        state = super().reset_state(frames)
        state[0][:, 2] += self.spec.env.reset_height
        return state

    def reset_joints(self, q, qd):
        # Perturb the anatomical pose first, then enforce both position and
        # velocity constraints for the motor shafts, also on masked resets.
        q, qd = super().reset_joints(q, qd)
        ids = self.mdp.anatomical
        return self.spec.complete_joints(q.index_select(-1, ids), qd.index_select(-1, ids))

    def position_target(self, a, xi):
        # The PD targets are in motor space. No actuator drives ankle pitch/roll.
        motor = project_motor_targets(self.mdp.motor_default + self.alpha * a)
        return torch.zeros_like(self.prev_target).index_copy_(1, self.mdp.motors, motor)


class Mini3MimicMDP(MDP):
    def __init__(self, kin, motion, robot, layout, reward: RewardCfg):
        dev = kin.device
        q0 = torch.tensor(robot.default_joint_pos_list(), device=dev)
        super().__init__(kin, motion, q0, layout.dim, robot.sensing, reward)
        self.env_cfg = robot.env
        self.task = robot.env.task
        self.obs_dim = FRAME_WIDTH[self.task]
        self.lab = lab_order(JOINT_NAMES, dev)
        self.anatomical = torch.tensor([PHYSICAL_NAMES.index(n) for n in JOINT_NAMES], device=dev)
        self.motors = torch.tensor([PHYSICAL_NAMES.index(n) for n in CONTROL_NAMES], device=dev)
        self.motor_default = q0[self.motors]
        self.commands = self.reference_commands()
        self.obs_noise = self.noise(dev)
        self.feet = [robot.tracked_bodies.index(f"{side}_ankle_roll_link") for side in ("left", "right")]

    def reference_commands(self):
        m = self.motion
        return torch.cat((m.q[:, self.anatomical], m.qd[:, self.anatomical]), -1)

    def noise(self, device):
        # Noise is added after scaling joint velocity by 0.1.
        return torch.tensor([0.] * 42 + [.1] * 3 + [.05] * 3 + [.01] * 21 + [.02] * 21 + [0.] * 21,
                            device=device)

    @staticmethod
    def imu_frame(S):
        R, w = S[1], S[3]
        return torch.cat((mv3(R.transpose(-1, -2), w), -R[..., 2, :]), dim=-1)

    def imagined_imu(self, S, S1, state):
        """Interpolate the 50 Hz model states at the recorded per-episode sensor delay."""
        previous, delay = state.split((6, 1), -1)
        fraction = delay / CONTROL_DT
        current = self.imu_frame(S)
        output = torch.lerp(self.imu_frame(S1), current, fraction.clamp(max=1))
        output = torch.lerp(output, previous, (fraction - 1).clamp(min=0))
        return output, torch.cat((current, delay), -1)

    def obs(self, S, a_prev, xi, f, imu=None):
        encoders = (*S[:4], S[4].index_select(-1, self.motors), S[5].index_select(-1, self.motors))
        return observation_frame(self.task, encoders, a_prev, self.commands[f], self.motor_default, self.lab, imu)


def planar_velocity(S):
    """Heading-aligned xy velocity and angular speed about world z."""
    _, R, v, w, _, _ = S
    local = mv3(yaw_mat(R).transpose(-1, -2), v)
    return torch.cat((local[..., :2], w[..., 2:3]), -1)


class Mini3WalkMDP(Mini3MimicMDP):
    """Condition walking on velocity, with a privileged motion reference for training."""

    def reference_commands(self):
        # Average the demonstration's local twist around each frame. Clip-local
        # bounds avoid mixing turns or directions across motion boundaries.
        m = self.motion
        velocity = planar_velocity((m.root_p, m.root_R, m.root_v, m.root_w, m.q, m.qd))
        prefix = torch.cat((torch.zeros_like(velocity[:1]), velocity.cumsum(0)))
        frames = torch.arange(m.num_frames, device=m.device)
        radius = self.env_cfg.command_window // 2
        start = torch.maximum(frames - radius, m.clip_start[m.clip_id])
        end = torch.minimum(frames + radius, m.clip_end[m.clip_id]) + 1
        return (prefix[end] - prefix[start]) / (end - start).unsqueeze(-1)

    def noise(self, device):
        return torch.tensor([.2] * 3 + [.05] * 3 + [0.] * 3 + [.03] * 21 + [1.75] * 21 + [0.] * 21,
                            device=device)

    def reward(self, S, f, a, a_prev, terms=False, w_contact=0.0):
        r, info = super().reward(S, f, a, a_prev, terms=True, w_contact=w_contact)
        # f labels the post-action state. The actor saw the command at f-1.
        cfg = self.env_cfg
        diff = planar_velocity(S) - self.commands[f - 1]
        lin = torch.exp(-diff[..., :2].square().sum(-1) / cfg.linear_std**2)
        yaw = torch.exp(-diff[..., 2].square() / cfg.yaw_std**2)
        speed = MAX_STEP_REWARD * (0.7 * lin + 0.3 * yaw)
        # Preserve action smoothness, contact and joint-limit costs at full strength.
        r = r + cfg.velocity_weight * (speed - info["track"])
        if terms:
            info["velocity"] = speed
            return r, info
        return r


def make_mdp(kin, motion, robot, layout, reward):
    cls = Mini3WalkMDP if isinstance(robot.env, Mini3WalkCfg) else Mini3MimicMDP
    return cls(kin, motion, robot, layout, reward)
