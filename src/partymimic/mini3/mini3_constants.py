"""Mini3 Daisy Shell, the 21 anatomical motion joints and its 21 driven shafts."""
from __future__ import annotations

import math

import mujoco
import torch
from mjlab.actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from partymimic.dr import DomainRandCfg
from partymimic.robot import RobotSpec, TrackingEnvCfg

from .ankle import ASSETS, expand_state
from .motions import GMR_JOINT_NAMES, load_gmr

MJCF_PATH = str(ASSETS / "mini3.xml")
JOINT_NAMES = GMR_JOINT_NAMES
CONTROL_NAMES = tuple(name.replace("ankle_pitch", "ankle_motor_l").replace("ankle_roll", "ankle_motor_r")
                      for name in JOINT_NAMES)
# In each shank the two crank bodies are siblings of the passive foot assembly.
PHYSICAL_NAMES = tuple(
    joint for name in JOINT_NAMES for joint in (
        (name, name.replace("roll", "motor_l"), name.replace("roll", "motor_r"))
        if "ankle_roll" in name else (name,)
    )
)
TRACKED_BODIES = tuple(["base_link"] + [name.replace("_joint", "_link") for name in JOINT_NAMES])

# (joint expression, Kp, Kd, available peak Nm, no-load shaft RPM).
# RZ's shaft PD on the closed ankles uses one identical controller per motor.
_MOTOR_GROUPS = (
    (".*_(hip_pitch|knee_pitch)_joint", 60., 4.5, 55.1, 174.),
    (".*_(hip_roll|hip_yaw)_joint|waist_yaw_joint", 45., 4., 25.1, 174.),
    (".*_ankle_motor_[lr]_joint", 50., 1.2, 25.1, 174.),
    (".*_(shoulder_(pitch|roll|yaw)|elbow_pitch)_joint", 30., 2., 10.1, 235.),
)
RATED_RPM = 120.


def default_joint_positions(task: str) -> dict[str, float]:
    """Isaac Lab get-up and walk share the Daisy 0.2 rad standing posture."""
    if task not in ("mimic", "walk"):
        raise ValueError(f"Unknown Mini3 task {task!r}")
    result = dict.fromkeys(JOINT_NAMES, 0.)
    for side in ("left", "right"):
        result[f"{side}_hip_pitch_joint"] = -0.2
        result[f"{side}_knee_pitch_joint"] = 0.4
        result[f"{side}_ankle_pitch_joint"] = -0.2
        result[f"{side}_shoulder_roll_joint"] = 0.25 if side == "left" else -0.25
        result[f"{side}_elbow_pitch_joint"] = 1.
    return result


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(MJCF_PATH)
    for act in list(spec.actuators):
        spec.delete(act)
    spec.option = mujoco.MjSpec().option  # outer scene owns the timestep/solver
    return spec


def complete_joints(q, qd):
    return expand_state(q, qd, PHYSICAL_NAMES)


def _physical_defaults(task: str):
    q = torch.tensor(list(default_joint_positions(task).values()), dtype=torch.float64)
    q_full, _ = complete_joints(q, torch.zeros_like(q))
    return dict(zip(PHYSICAL_NAMES, q_full.tolist(), strict=True))


def get_robot_cfg() -> EntityCfg:
    # mjlab's linear DC torque envelope is capped at peak. Set its extrapolated
    # zero-speed intercept so the linear segment intersects peak at rated RPM.
    actuators = tuple(
        DcMotorActuatorCfg(target_names_expr=(pattern,), stiffness=kp, damping=kd,
                           effort_limit=peak, saturation_effort=peak * no_load / (no_load - RATED_RPM),
                           velocity_limit=no_load * math.tau / 60.)
        for pattern, kp, kd, peak, no_load in _MOTOR_GROUPS
    )
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=(0., 0., 0.494),
                                             joint_pos=_physical_defaults("mimic"),
                                             joint_vel={".*": 0.}),
        spec_fn=get_spec,
        articulation=EntityArticulationInfoCfg(actuators=actuators, soft_joint_pos_limit_factor=0.95),
    )


def make_spec(env: TrackingEnvCfg, motion_dir: str, dr: DomainRandCfg) -> RobotSpec:
    return RobotSpec(
        name="mini3", mjcf_path=MJCF_PATH, joint_names=PHYSICAL_NAMES, control_names=CONTROL_NAMES,
        tracked_bodies=TRACKED_BODIES, default_joint_pos=_physical_defaults(env.task),
        action_scale=dict.fromkeys(CONTROL_NAMES, 0.25), com_body="base_link",
        com_range=((0., 0.), (0., 0.), (0., 0.)), robot_cfg=get_robot_cfg, motion_dir=motion_dir,
        motion_glob="*.pkl", load_motion=load_gmr, env=env, dr=dr, complete_joints=complete_joints,
    )
