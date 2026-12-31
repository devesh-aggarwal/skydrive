# Skydrive

Utilitarian dual-camera teleoperation interface for controlling a **Hiwonder SO-ARM101 6-axis robotic arm** using **OpenAI Skydive** (the real-time desktop computer-use agent in ChatGPT for macOS).

Skydrive renders live **overhead** and **hand-eye** camera feeds side-by-side above a compact, clickable, keyboard-driven Cartesian IK control dock so Skydive can see the workspace and drive the arm using standard keyboard strokes or button clicks.

---

## Hardware & Kit Reference

- **Kit**: Hiwonder SO-ARM101 6-Axis Robotic Arm — **Advanced Kit** (pre-assembled leader + follower arms, dual cameras, 4-port USB hub, 2× 12V 5A DC5.5×2.5 adapters, 4× 2-inch G-clamps, USB-C data cables).
  - Product link: https://www.amazon.com/gp/product/B0HGDCBWWV?th=1
- **Kinematics**: Official `so101_new_calib.urdf` (vendored in `assets/so101_new_calib.urdf`).
- **Actuators** (from Hiwonder SO-ARM101 User Manual):

| Arm | Servo Model | Reduction Ratio | Stall Torque (@ 11.1V) | Speed (@ 11.1V) | Voltage | Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Follower** | 6× **HX-30HM** | 1:345 | 30 kg·cm | 0.19 s / 60° | 9–12.6V | Actuator arm driven by Skydrive / policies |
| **Leader** | 6× **HX-10HM** | 1:147 | 10 kg·cm | 0.10 s / 60° | 9–12.6V | Low-backdrive manual teleop arm (not required for Skydrive) |

### Local Machine Configuration (macOS)

- **Conda environment**: `lerobot` (LeRobot `0.7.2`, Python 3.12, repo at `~/lerobot`)
- **Follower arm**:
  - `--robot.type=so101_follower`
  - `--robot.port=/dev/cu.usbmodem5CE51163111`
  - `--robot.id=my_awesome_follower_arm`
  - Calibration: `~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_awesome_follower_arm.json`
- **Leader arm** (manual teleop only):
  - `--teleop.type=so101_leader`
  - `--teleop.port=/dev/cu.usbmodem5CE51219741`
  - `--teleop.id=my_awesome_leader_arm`
  - Calibration: `~/.cache/huggingface/lerobot/calibration/teleoperators/so_leader/my_awesome_leader_arm.json`
- **Cameras**:
  - `fixed` (overhead): OpenCV index `0`, `640x480 @ 30fps`
  - `handeye` (wrist/gripper): OpenCV index `1`, `640x480 @ 30fps`

### Baseline LeRobot Teleop Command

```bash
conda activate lerobot
lerobot-teleoperate \
  --robot.type=so101_follower \
  --robot.port=/dev/cu.usbmodem5CE51163111 \
  --robot.id=my_awesome_follower_arm \
  --robot.cameras="{fixed: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, handeye: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}" \
  --teleop.type=so101_leader \
  --teleop.port=/dev/cu.usbmodem5CE51219741 \
  --teleop.id=my_awesome_leader_arm \
  --display_data=true
```

### Important Hardware Notes (from Manual)

- **Power & mounting**: Power the follower arm with its 12V 5A DC adapter and clamp the base securely to the table with the included G-clamps before enabling torque.
- **Leader arm not required**: Skydrive only connects to the follower arm and the two cameras; the leader arm can remain disconnected.
- **USB ports & camera indices**: Replugging USB cables or hubs can change `/dev/cu.usbmodem*` paths or swap OpenCV camera indices `0` and `1`. Re-check with:
  ```bash
  ls /dev/cu.usbmodem*
  lerobot-find-cameras opencv
  ```
- **USB bandwidth**: If a camera drops frames or fails to open through the USB hub, connect at least one camera directly to an onboard Mac USB port.
- **Recalibration**: If motion directions or joint ranges drift, place the arm in its mechanical rest pose and re-run `lerobot-calibrate` (type `c` when prompted to overwrite).

---

## Quickstart

```bash
conda activate lerobot
cd ~/code/skydrive
pip install --no-deps -e .
```

### Run on the Real Robot

```bash
conda activate lerobot
python -m skydrive
```

Open **http://127.0.0.1:8420** in your browser, position the window clearly on screen, and hand control to OpenAI Skydive.

> **macOS Camera Permission**: Run `python -m skydrive` from a terminal app (Terminal / iTerm2) that has macOS Camera permission in *System Settings → Privacy & Security → Camera*.

### Run in Simulation / Mock Mode (No Robot or Cameras Needed)

```bash
conda activate lerobot
python -m skydrive --mock
```

### CLI Options

```text
--port /dev/cu.usbmodem5CE51163111   Follower arm serial port
--robot-id my_awesome_follower_arm   LeRobot calibration ID
--fixed-cam 0                        Overhead camera index/path
--handeye-cam 1                      Hand-eye camera index/path
--xy-yaw 0                           Rotate WASD plane (0, 90, 180, 270 deg)
--z-min 0.015                        Minimum safe Z height in meters (table guard)
--http-port 8420                     Local web UI port
--mock                               Simulate robot & cameras
--no-cameras                         Connect robot without opening cameras
--no-browser                         Do not automatically open the browser on startup
--keep-alive                         Keep server running after the browser tab is closed
--no-park                            Skip graceful park motion before torque-off on exit
```

---

## Controls

Every control works via **keyboard tap/hold** or **clicking/holding the on-screen keycap button**. Each tap executes one discrete, predictable step (ideal for Skydive's vision-action loop); holding repeats smoothly at 10 Hz.

> `Esc` is intentionally unbound because **double-Esc** is OpenAI Skydive's built-in abort shortcut on macOS.

| Key | IK Mode (Default) | Joint Mode (`M`) |
| :--- | :--- | :--- |
| `W` / `S` | Move Forward / Back (`+X` / `-X`) | `shoulder_lift` `+` / `-` |
| `A` / `D` | Move Left / Right (`+Y` / `-Y`) | `shoulder_pan` `+` / `-` |
| `R` / `F` | Move Up / Down (`+Z` / `-Z`) | `elbow_flex` `+` / `-` |
| `Q` / `E` | Rotate Gripper CCW / CW (`wrist_roll`) | `wrist_roll` `-` / `+` |
| `T` / `G` | Tilt Gripper Pitch Up / Down | `wrist_flex` `+` / `-` |
| `J` / `K` | Open / Close Gripper (step) | `gripper` `+` / `-` |
| `O` / `C` | Full Open (85%) / Shut (5%) | — |
| `1` / `2` / `3` | Step size: **FINE** (5 mm) / **MED** (15 mm) / **COARSE** (35 mm) | 2.5° / 7° / 15° |
| `M` | Toggle `IK` / `JOINT` mode | Toggle `IK` / `JOINT` mode |
| `H` | Smooth move to neutral **HOME** hover pose | Same |
| `P` | Smooth move to compact resting **PARK** pose | Same |
| `X` | **STOP** (freeze target at current position) | Same |

Use the **ROT** button above either camera feed to rotate mounted cameras in 90° steps, and **XY 0°** above the overhead feed to align `W/A/S/D` with the overhead image orientation.

---

## Architecture & Why IK (with Joint Fallback)

- **Why Cartesian IK is the default**: OpenAI Skydive watches a live video stream of your desktop and issues mouse/keyboard actions. On a 6-axis arm, translating straight toward an object in joint space requires coupled nonlinear coordination across `shoulder_lift`, `elbow_flex`, and `wrist_flex`. Our pure-NumPy Damped Least Squares IK solver (`skydrive/kinematics.py`, ~0.3 ms/solve against `so101_new_calib.urdf`) decouples the 5-DOF arm into `(X, Y, Z)` translation + constant gripper `pitch` (4 DOFs) plus independent `wrist_roll` (5th DOF) and `gripper` (6th DOF).
- **Why discrete steps + step presets matter**: Continuous key-holding is sensitive to VLM loop latency; discrete steps with `1 FINE / 2 MED / 3 COARSE` let Skydive approach fast in Coarse mode and align precisely in Fine mode.
- **Safety**: 50 Hz synchronized Cartesian trajectory interpolation, per-joint lead-lag & physical contact guard, optional calibrated Z floor (`--z-min`), graceful park + torque ramp-down on exit, and instant `STOP [X]` / `TORQUE` toggle.
