# Mini3 Daisy Shell

The body geometry, contact shapes, reduced visual meshes and inertias come from
`mini3_lab/robolab/data/robots/roboparty/mini3_daisy_shell`. The source
`mjcf/mini3.xml` SHA-256 is
`c2bbb6f4e28efabca49350bf8dc2c9efae658f7c1cc14a4f7d31563a44c19395`.

The four extra crank bodies, foot anchor sites and constant-length spatial
tendons follow `RZ_mini3_mjlab/mimic-lite/mini3_mjlab/ankle.py`. The crank
pivots are placed relative to this shell's ankle origins. Each foot has a
22 mm crank pair and rods of 89.451 and 148.271 mm. The right foot swaps the
short and long branches. Pitch and roll joints are passive, with roll stops
at ±0.4 rad and shaft stops at ±50°. `motor_workspace.csv` holds the
512 left-side boundary radii from RZ's `ankle_motor_workspace.py`. The
right-side boundary follows by exchanging and negating the two shaft angles.
The XML contains torque motors. The mjlab entity config installs their
position PD and torque–speed limits.

The output-shaft parameters in `mini3.xml` are read from these
`mjlab_pace/runs` fit records. Encoder offsets are zero.

| Motor | Fit record | Armature (kg·m²) | Viscous damping (N·m·s/rad) | Dry friction (N·m) |
|---|---|---:|---:|---:|
| 10D, shoulder/elbow | `10d/fixed_armature/fit.json` | 0.004 | 0.076233588 | 0.034188215 |
| 25D, hip roll/yaw, waist and ankle shafts | `25d/25d-kp8-kd1_9_amp0_5_freq0_1-6/fit.json` | 0.024511380 | 0.035056577 | 0.199149567 |
| 55D, hip pitch/knee | `55d/55d-kp12-kd2_3_amp0_2_freq0_1-10/fit.json` | 0.041998019 | 0.072828430 | 0.300966434 |

MuJoCo applies the armature, damping and dry friction once per driven shaft.
The four passive ankle outputs carry zero motor losses. Policy commands are
held for ten 2 ms physics and PD steps. The standalone model selects
`implicitfast`, supported by the project's MuJoCo 3.11 lock.
