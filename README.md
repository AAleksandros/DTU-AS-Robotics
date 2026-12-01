# Robot arm that types "hello world"

DTU course 34753 Robotics, semester project, group 15.
Members: Aleksandros Aleksi (s263273), Arne Schäfer (s252870), Manuel Vallina (s263122),
Zhengang An (s261378).

A 4-DOF Dynamixel arm with a camera on its last link looks at a keyboard, finds the keys
"H E L O W R D" and the space bar with template matching, maps their pixels to robot coordinates
with a homography, and presses them with a stylus using inverse kinematics.

Demo video: https://youtu.be/Xt3GkzKq_tc
- first part, slow version, `type_hello_world.py`: goes back to the look pose and takes a new photo before every key
- second part, fast version, `type_hello_world_fast3.py`: one photo at the start, then key after key

## Hardware

- 4-DOF arm with AX-12A Dynamixel servos (protocol 1.0, 1 Mbaud), USB serial adapter
- USB camera mounted on link 4
- Stylus on link 4 that presses the keys

## Install

```bash
pip install -r requirements.txt
```

The serial port is `SERIAL_PORT` at the top of `Python/MyRobot.py` (Windows: `COM7`, set yours from
Device Manager; Mac/Linux: picked automatically). The camera index is `CAMERA_INDEX` at the top of
`Python/vision/calibrate_homography.py` and is saved into the calibration file.

## Usage: Problem 11a

Run from `Python/vision/` (`read_angles.py` from `Python/`):

1. `python ../read_angles.py`: motors off, move the arm by hand until the camera sees the whole
   keyboard, and note the angles. Put them in `LOOK_POSE` in `calibrate_homography.py`.
2. `python calibrate_homography.py`: touch 7 keys with the stylus (forward kinematics gives their
   position), then click the same keys in the photo. Saves `H`, the key height and the look pose
   to `calib_homography.npz`.
3. `python make_templates.py ../images/calib_photo.jpg`: click each letter once. Saves one template
   per letter and the space bar offset to `templates/`.
4. `python type_hello_world_fast3.py`: place the keyboard until every key is green in the preview,
   press Enter, then click into a text editor before the countdown ends.

Steps 1-3 are already done; their results are in the repo. Redo them only if the key height
changes (another keyboard or table), the camera moves in its mount, or the robot changes.

Other scripts in `vision/`: `type_hello_world.py` (slow version), `type_hello_world_fast2.py`
(one photo, but back to the look pose between keys), `detect_keys.py` (detection on a saved photo or
live), `click_touch.py` (click a key in the image and the arm touches it).

## Problem scripts

Run from `Python/`. None of them needs the robot.

| Problem | File |
|---------|------|
| 1-2 | `problem1_2_kinematics.py`: DH forward kinematics (stylus and camera), all IK solutions |
| 3 | `problem3_circle_ik.py`: 37 configurations on the circle |
| 4 | `MyRobot.py` `jacobian()`; full 6x4 Jacobian in `problem8_9_condition_torques.py` |
| 5 | in the report (no script) |
| 6 | `problem6_quintic_trajectory.py`: quintic polynomials through the 5 knots |
| 7 | reproduced in `problem8_9_condition_torques.py` |
| 8-9 | `problem8_9_condition_torques.py`: condition number and static joint torques (writes two PDFs) |
| 10 | `problem10_dynamics.py`: D, C, g and joint torques along the trajectory (writes a CSV and a plot) |

`test_kinematics.py` checks FK/IK/Jacobian in `MyRobot.py` (prints "all kinematics checks passed").

## Folder structure

```
README.md
requirements.txt
.gitignore
Python/
  MyRobot.py                    servo comms, FK, IK, Jacobian (shared)
  read_angles.py                read joint angles while moving the arm by hand
  test_kinematics.py            self-checks for the kinematics
  problem1_2_kinematics.py
  problem3_circle_ik.py
  problem6_quintic_trajectory.py
  problem8_9_condition_torques.py
  problem10_dynamics.py
  vision/
    calibrate_homography.py     one-time: touch 7 keys + click them -> H, key height
    make_templates.py           one-time: one template per letter + space bar offset
    detect_keys.py              top-hat + template matching + acceptance checks
    click_touch.py              pixel_to_base (H), plan_touch (IK above/press)
    arm.py                      move_exact, wait_until_still
    type_hello_world.py         slow version
    type_hello_world_fast2.py
    type_hello_world_fast3.py   final fast version
    calib_homography.npz        saved H, key height, look pose
    templates/                  letter templates
```
