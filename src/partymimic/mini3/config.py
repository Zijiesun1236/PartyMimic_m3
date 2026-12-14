"""Daisy Shell task presets shared by training and checkpoint evaluation."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from ..dr import DomainRandCfg
from ..robot import RobotSpec, TrackingEnvCfg

MOTIONS = Path(__file__).resolve().parents[3] / "data/motions"


@dataclass(frozen=True)
class Mini3EnvCfg(TrackingEnvCfg):
    decimation: int = 10
    action_lag: tuple[int, int] = (0, 2)
    imu_delay_s: tuple[float, float] = (0.008, 0.026)
    drive_range: tuple[float, float] = (0.8, 1.2)
    start_from_first: float = 0.0
    reset_height: float = 0.0
    task: str = "mimic"
    library: str = "mini3_get_up"

    def robot(self) -> RobotSpec:
        from .mini3_constants import make_spec

        dr = DomainRandCfg(
            joint_offset={}, static=True,
            friction_range=(0.8, 1.2), friction_geoms=".*_ankle_roll_link_collision_.*",
            armature_range=self.drive_range, damping_range=self.drive_range,
            frictionloss_range=self.drive_range,
            reset_joint_pos=0.04, reset_pos=(0.02, 0.02, 0.005),
            reset_rot=(0.05, 0.05, 0.1), reset_lin_vel=(0.1, 0.1, 0.05),
            reset_ang_vel=(0.1, 0.1, 0.15),
        )
        return make_spec(self, str(MOTIONS / self.library), dr)

    def train_defaults(self) -> dict:
        drive = ",".join(map(str, self.drive_range))
        return dict(
            act_lag=",".join(map(str, self.action_lag)), hist=self.history,
            dr_armature=drive, dr_damping=drive, dr_frictionloss=drive,
            dr_solref="", dr_torsion="", wrist_payload=0., wrist_kernel=0., wrist_ori_kernel=0.,
            pi_ref_skip=False, wm_mirror=0., div_k=0, contact_floor=True,
            # Keep the 32-step policy objective on a single 8 GB GPU.
            num_envs=512, buffer_steps=256, wm_batch=512, pi_batch=256,
            goal_frames=1, pi_lr_mult=1., action_noise=0.04,
            reference_init_steps=800 if self.task == "mimic" else 0,
        )


@dataclass(frozen=True)
class Mini3MimicCfg(Mini3EnvCfg):
    history: int = 5
    max_episode_steps: int = 750
    start_from_first: float = 0.25
    reset_height: float = 0.02


@dataclass(frozen=True)
class Mini3WalkCfg(Mini3EnvCfg):
    task: str = "walk"
    library: str = "mini3_walk"
    history: int = 10
    command_window: int = 31
    velocity_weight: float = 0.6
    linear_std: float = 0.35
    yaw_std: float = 0.5


def mini3_env(task: str) -> Mini3EnvCfg:
    if task == "walk":
        return Mini3WalkCfg()
    if task == "mimic":
        return Mini3MimicCfg()
    raise ValueError(f"Unknown Mini3 task {task!r}")


def configure_training(parser, args):
    """Use Mini3 defaults only for flags the caller omitted."""
    if args.robot != "mini3":
        if args.task != "mimic":
            parser.error("--task walk requires --robot mini3")
        return args
    cfg = mini3_env(args.task)
    parser.set_defaults(**cfg.train_defaults())
    args = parser.parse_args()
    if args.hist != cfg.history:
        parser.error(f"Mini3 {cfg.task} requires --hist {cfg.history} for the mini3_lab actor")
    if args.reference_init_steps < 0 or (cfg.task != "mimic" and args.reference_init_steps):
        parser.error("--reference_init_steps is a nonnegative number of Mini3 mimic initialization steps")
    try:
        low, high = map(int, args.act_lag.split(","))
        if not 0 <= low <= high <= cfg.decimation:
            raise ValueError
    except ValueError:
        parser.error(f"--act_lag must be two ordered integers in 0..{cfg.decimation}")
    if min(args.buffer_steps, args.warmup_steps) < args.wm_window:
        parser.error("Mini3 requires --buffer_steps and --warmup_steps to cover --wm_window")
    if args.interface != "joint" or args.obs_err != "none" or args.pi_ref_skip or args.ref_enc != "mlp":
        parser.error("Mini3 uses the fixed mini3_lab actor contract (joint, no reference skip)")
    if args.grip or args.wrist_payload or args.wrist_kernel or args.wrist_ori_kernel or args.terrain:
        parser.error("Mini3 mimic/walk use flat ground and have no wrist or grip channels")
    if args.wm_mirror or args.rate_ref or args.dr_kp or args.dr_kd or args.dr_torsion:
        parser.error("Mini3 shaft actuation requires the Mini3 mirror, rate and drive settings")
    if not 0 < args.walk_velocity_weight < 1:
        parser.error("--walk_velocity_weight must be strictly between 0 and 1")
    return args


def configure_robot(robot: RobotSpec, options: dict) -> RobotSpec:
    """Apply the same motor scales and task parameters for training and evaluation."""
    env = robot.env
    if isinstance(env, Mini3WalkCfg):
        env = replace(env, velocity_weight=options.get("walk_velocity_weight", env.velocity_weight))
    drives = {}
    for key in ("armature", "damping", "frictionloss"):
        name = "dr_" + key
        if name in options:
            bounds = options[name]
            drives[key + "_range"] = tuple(map(float, bounds.split(","))) if bounds else None
    return replace(robot, env=env, dr=replace(robot.dr, **drives))
