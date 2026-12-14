"""Export a Mini3 training checkpoint with its lab-order observation/action interface.

    python tools/export_mini3_onnx.py --ckpt logs/<run>/last.pt --out policy.onnx

The controller supplies one float32 history row and receives 21 raw actions in
Isaac Lab slot order. Walk clamps both packed observations and raw actions to
[-100, 100]. Mimic uses their full range. Feed the resulting normalized action
back as previous_actions. For PD, compute default_joint_pos + action_scale * a,
project each ankle motor pair into its coupled workspace, then write the targets
by motor name. The ONNX metadata embeds the workspace and both permutations.
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
import torch

from partymimic.mini3.actor import FRAME_WIDTH, LAB_CONTROL_NAMES, TASK_HISTORY, Mini3Policy
from partymimic.mini3.ankle import _workspace
from partymimic.mini3.motions import LAB_JOINT_NAMES


def ankle_workspace() -> str:
    """Serialize the same sector lookup used by Mini3Sim.position_target."""
    planes, centre = _workspace(torch.device("cpu"), torch.float64)
    return json.dumps({
        "version": 1,
        "units": "radians",
        "sectors": len(planes),
        "left_centre_rad": centre.tolist(),
        "left_edge_normal_over_offset": planes.tolist(),
        "pair_indices_lab": {
            side: [LAB_CONTROL_NAMES.index(f"{side}_ankle_motor_{suffix}_joint") for suffix in ("l", "r")]
            for side in ("left", "right")
        },
        "right_to_left": "(-motor_r, -motor_l)",
        "left_to_right": "(-motor_r, -motor_l)",
        "projection": [
            "For the right ankle first map the pair to left coordinates.",
            "d = pair - left_centre_rad",
            "k = floor((atan2(d[1], d[0]) + pi) * sectors / (2*pi)) modulo sectors",
            "s = max(1, dot(left_edge_normal_over_offset[k], d))",
            "When s > 1 replace the pair by left_centre_rad + d / s.",
            "For the right ankle map the projected pair back to right coordinates.",
        ],
    }, separators=(",", ":"))


def export(checkpoint: Path, output: Path) -> None:
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    args = ck["args"]
    if args.get("robot") != "mini3" or args.get("task") not in TASK_HISTORY:
        raise ValueError("Expected a Mini3 mimic or walk checkpoint")
    task = args["task"]
    # pi is the deployable policy (EMA when enabled), for both last.pt and small checkpoints.
    policy = Mini3Policy(task, LAB_JOINT_NAMES).eval()
    policy.load_state_dict(ck["pi"])

    names = args["control_names"]
    if len(names) != len(LAB_CONTROL_NAMES) or set(names) != set(LAB_CONTROL_NAMES):
        raise ValueError("Expected all 21 Mini3 control names, including the four ankle motor shafts")
    permutation = [names.index(name) for name in LAB_CONTROL_NAMES]

    def lab_values(key):
        values = np.asarray(args[key], dtype=np.float32)
        if values.shape != (21,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid Mini3 checkpoint {key}")
        return ",".join(f"{v:.9g}" for v in values[permutation])

    mimic = task == "mimic"
    meta = {
        "task": task,
        "joint_names": ",".join(LAB_CONTROL_NAMES),
        "mjcf_control_names": ",".join(names),
        "lab_from_mjcf": json.dumps(permutation),
        "mjcf_from_lab": json.dumps(np.argsort(permutation).tolist()),
        "permutation_semantics": "lab = mjcf[lab_from_mjcf], mjcf = lab[mjcf_from_lab] for 21 driven coordinates",
        "control_space": "motor",
        "action_scale": lab_values("control_scale"),
        "default_joint_pos": lab_values("control_default"),
        "action_clip": "none" if mimic else "100",
        "observation_clip": "none" if mimic else "100",
        "previous_actions": "last normalized action after action_clip, before scale, offsets, and workspace projection",
        "target_rule": "apply symmetric action_clip when set, compute default_joint_pos + action_scale * action "
                       "in lab order, project both ankle motor pairs with ankle_target_workspace, then permute "
                       "the 21 motor targets into the controller's order by name",
        "ankle_target_workspace": ankle_workspace(),
        "control_dt": "0.02",
        "observation_history": str(TASK_HISTORY[task]),
        "history_layout": "term_first_oldest_to_newest" if mimic else "time_first_oldest_to_newest",
        "joint_velocity_observation_scale": "0.1" if mimic else "1",
        "observation_names": ("reference_joint_pos_and_vel,base_ang_vel,projected_gravity,"
                              if mimic else "base_ang_vel,projected_gravity,velocity_commands,")
                             + "joint_pos_rel,joint_vel,previous_actions",
    }
    if mimic:
        meta["motion_joint_names"] = ",".join(LAB_JOINT_NAMES)
    obs = torch.zeros(1, TASK_HISTORY[task] * FRAME_WIDTH[task])
    stream = io.BytesIO()
    torch.onnx.export(policy.actor, (obs,), stream, input_names=["obs"], output_names=["actions"],
                      opset_version=18, dynamo=False)
    model = onnx.load_model_from_string(stream.getvalue())
    onnx.helper.set_model_props(model, meta)
    onnx.checker.check_model(model)
    evaluator = ReferenceEvaluator(model)
    rng = torch.Generator().manual_seed(19)
    with torch.inference_mode():
        for _ in range(4):
            obs = torch.randn(obs.shape, generator=rng)
            actual, = evaluator.run(["actions"], {"obs": obs.numpy()})
            np.testing.assert_allclose(actual, policy.actor(obs).numpy(), rtol=1e-4, atol=1e-5)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)
    print(f"{output}  {task}  obs {tuple(obs.shape)} -> actions (1, 21)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.ckpt, args.out)
