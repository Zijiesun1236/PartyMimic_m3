"""Regression checks for Mini3's 25-state / 21-drive training contract."""
import pickle
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from partymimic.dr import XiLayout
from partymimic.env import make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import RewardCfg
from partymimic.mini3.actor import LAB_CONTROL_NAMES, Mini3Policy, fit_reference, pack_history
from partymimic.mini3.ankle import project_motor_targets
from partymimic.mini3.motions import GMR_JOINT_NAMES, LAB_JOINT_NAMES
from partymimic.mini3.tasks import Mini3Sim, make_mdp, standing_trial
from partymimic.motion import MotionLib
from partymimic.robot import get_robot


class TestMini3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(23)
        cls.robot = get_robot("mini3")
        cls.kin = Kinematics(cls.robot, "cpu")
        cls.layout = XiLayout(cls.robot, "cpu")
        with tempfile.TemporaryDirectory() as path:
            q = np.zeros((60, 21))
            q[:, 4] = -0.2
            q[:, 5] = 0.1
            for i, speed in enumerate((0.4, -0.2)):
                pos = np.zeros((60, 3))
                pos[:, 0] = np.arange(60) * speed / 50
                pos[:, 2] = 0.47
                clip = dict(root_pos=pos, root_rot=np.tile([0, 0, 0, 1], (60, 1)), dof_pos=q, fps=50.)
                with open(Path(path) / f"walk{i}.pkl", "wb") as file:
                    pickle.dump(clip, file)
            cls.motion = MotionLib.from_dir(path, cls.robot, cls.kin, "cpu")

    def test_command_starts_from_rest(self):
        trial = standing_trial(self.kin, "cpu")
        self.assertEqual(trial.num_frames, 251)
        self.assertFalse(trial.root_v.any() or trial.root_w.any() or trial.qd.any())
        torch.testing.assert_close(trial.q[0], torch.tensor(self.robot.default_joint_pos_list()))

    def test_identified_drives_and_passive_outputs(self):
        model = mujoco.MjModel.from_xml_path(self.robot.mjcf_path)
        driven = {model.joint(int(i)).name for i in model.actuator_trnid[:, 0]}
        self.assertEqual(driven, set(self.robot.control_names))
        for name in self.robot.joint_names:
            if "shoulder" in name or "elbow" in name:
                expected = (.004, .076233588, .034188215)
            elif "hip_pitch" in name or "knee" in name:
                expected = (.041998019, .072828430, .300966434)
            elif "ankle_pitch" in name or "ankle_roll" in name:
                expected = (0., 0., 0.)
            else:
                expected = (.024511380, .035056577, .199149567)
            i = model.joint(name).dofadr.item()
            actual = (model.dof_armature[i], model.dof_damping[i], model.dof_frictionloss[i])
            np.testing.assert_allclose(actual, expected, atol=1e-9, err_msg=name)

    def test_motor_pair_projection(self):
        targets = torch.randn(64, 21) * 2
        targets[:, 10:12] = -targets[:, 4:6].flip(-1)
        projected = project_motor_targets(targets)
        torch.testing.assert_close(projected[:, 10:12], -projected[:, 4:6].flip(-1))
        self.assertTrue((projected[:, 4:6].abs() <= np.deg2rad(50)).all())
        self.assertTrue((projected[:, 12:] == targets[:, 12:]).all())
        torch.testing.assert_close(projected, project_motor_targets(projected))

    def test_mimic_initialization(self):
        mdp = make_mdp(self.kin, self.motion, self.robot, self.layout, RewardCfg())
        pi = Mini3Policy("mimic", GMR_JOINT_NAMES)
        scale = torch.tensor(self.robot.action_scale_list())
        with torch.random.fork_rng(devices=[]):
            fit_reference(pi, mdp, scale, 60)
        f = torch.arange(5)
        frames = mdp.obs(self.motion.ref_state(f), torch.randn(5, 21), None, f)
        target = self.motion.q[5, mdp.motors]
        predicted = mdp.motor_default + pi(frames[None])[0] * scale
        self.assertLess((predicted - target).square().mean().sqrt().item(), .05)

    def test_lab_history_and_motor_axes(self):
        m = self.motion
        for task, width in (("mimic", 555), ("walk", 720)):
            robot = get_robot("mini3", task)
            mdp = make_mdp(self.kin, m, robot, self.layout, RewardCfg())
            f = torch.arange(robot.env.history)
            states = m.ref_state(f)
            a = torch.arange(21.).expand(len(f), -1)
            frames = mdp.obs(states, a, None, f)
            obs = pack_history(task, frames[None])
            self.assertEqual(obs.shape, (1, width))
            ids = [robot.control_names.index(n) for n in LAB_CONTROL_NAMES]
            measured = [robot.joint_names.index(n) for n in LAB_CONTROL_NAMES]
            offsets = torch.tensor(robot.default_joint_pos_list())[measured]
            torch.testing.assert_close(frames[:, -63:-42], states[4][:, measured] - offsets)
            torch.testing.assert_close(frames[:, -21:], a[:, ids])
            if task == "mimic":
                ref = [robot.joint_names.index(n) for n in LAB_JOINT_NAMES]
                torch.testing.assert_close(frames[:, :21], m.q[f][:, ref])
                torch.testing.assert_close(obs[0, :210], frames[:, :42].flatten())
                torch.testing.assert_close(obs[0, -105:], frames[:, -21:].flatten())
            else:
                torch.testing.assert_close(mdp.commands[m.clip_end, 0], torch.tensor([.4, -.2]))
                torch.testing.assert_close(obs[0], frames.flatten())
            policy = Mini3Policy(task, GMR_JOINT_NAMES)
            torch.testing.assert_close(policy(frames[None])[:, ids], policy.actor(obs))

    def test_walk_gradient(self):
        robot = get_robot("mini3", "walk")
        mdp = make_mdp(self.kin, self.motion, robot, self.layout, RewardCfg())
        f = self.motion.clip_start + 1
        state = list(self.motion.ref_state(f))
        state[2] = torch.zeros_like(state[2], requires_grad=True)
        actions = torch.zeros(2, 21)
        reward = mdp.reward(state, f, actions, actions)
        grad, = torch.autograd.grad(reward.sum(), state[2])
        self.assertTrue(grad[0, 0] > 0 and grad[1, 0] < 0)

    def test_imagined_sensor_delay(self):
        mdp = make_mdp(self.kin, self.motion, self.robot, self.layout, RewardCfg())
        f = torch.arange(3)
        current = list(self.motion.ref_state(f))
        future = list(self.motion.ref_state(f + 1))
        current[3] = torch.ones(3, 3)
        future[3] = torch.full((3, 3), 2., requires_grad=True)
        previous = torch.zeros(3, 7)
        previous[:, 6] = torch.tensor([.008, .020, .026])
        sampled, history = mdp.imagined_imu(current, future, previous)
        torch.testing.assert_close(sampled[:, 0], torch.tensor([1.6, 1., .7]))
        torch.testing.assert_close(history[:, 6], previous[:, 6])
        sampled.sum().backward()
        torch.testing.assert_close(future[3].grad[:, 0], torch.tensor([.6, 0., 0.]))

    def test_closed_loop_reset_randomization_and_delay(self):
        r, m = self.robot, self.motion
        mdp = make_mdp(self.kin, m, r, self.layout, RewardCfg())
        env = Mini3Sim(make_sim(r), 3, r, m, mdp, "cpu", reset_noise=False)
        self.assertEqual(env.sim.mj_model.opt.timestep, .002)
        self.assertEqual(env.sim.mj_model.neq, 4)
        self.assertEqual(env.sim.mj_model.nu, 21)
        self.assertEqual(env.decimation, 10)
        self.assertFalse(env.layout.get(env.xi, "joint_offset").any())
        for name in ("armature", "damping", "frictionloss"):
            scale = env.layout.get(env.xi, name)
            self.assertEqual(scale.shape, (3, 21))
            self.assertTrue(((scale >= .8) & (scale <= 1.2)).all())
            self.assertTrue((scale.std(0) > 0).all())
        env.reset_masked(torch.tensor([True, False, True]), torch.zeros(3, dtype=torch.long))
        np.testing.assert_allclose(env.state()[4][0], m.q[0], atol=2e-6)
        model = env.sim.mj_model
        data = mujoco.MjData(model)
        data.qpos[:] = env.sim.data.qpos[0].numpy()
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(data.ten_length[:4], model.tendon_length0[:4], atol=2e-7)
        env.set_act_lag(2, 2)
        actions = torch.zeros(3, 21)
        mdp.obs_noise.zero_()
        first = env.observe()
        torch.testing.assert_close(first[:, 42:48], mdp.imu_frame(env.state()))
        out = env.step(actions)
        torch.testing.assert_close(out["o"], first)
        torch.testing.assert_close(out["obs_state"][:, -1:], env.delay)
        env.delay.fill_(.009)
        delayed = env.observe()
        torch.testing.assert_close(delayed[:, 42:48], (env.imu[:, -5] + env.imu[:, -6]) / 2)
        previous = env.prev_target.clone()
        actions[:, 4] = .4
        expected = env.position_target(actions, env.xi)
        self.assertGreater(float((expected - previous).abs().max()), .05)
        self.assertEqual(int((expected[0] != previous[0]).nonzero().item()), r.joint_names.index("left_ankle_motor_l_joint"))
        with patch.object(env.robot, "set_joint_position_target", wraps=env.robot.set_joint_position_target) as setter:
            env.step_core(actions)
        self.assertEqual(setter.call_count, 10)
        for i, call in enumerate(setter.call_args_list):
            torch.testing.assert_close(call.args[0], previous if i < 2 else expected)


if __name__ == "__main__":
    unittest.main()
