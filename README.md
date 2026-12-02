# Robot arm that types "hello world"

DTU course 34753 Robotics, semester project, group 15.
Members: Aleksandros Aleksi (s263273), Arne Schäfer (s252870), Manuel Vallina (s263122),
Zhengang An (s261378).

A 4-DOF Dynamixel arm with a camera on its last link looks at a keyboard, finds the keys
"H E L O W R D" and the space bar with template matching, maps their pixels to robot coordinates
with a homography, and presses them with a stylus using inverse kinematics (Problem 11a).

Demo video: https://youtu.be/Xt3GkzKq_tc
- first part, slow version, `type_hello_world.py`: goes back to the look pose and takes a new photo before every key
- second part, fast version, `type_hello_world_fast3.py`: one photo at the start, then key after key

## Install

Tested with Python 3.14.

```bash
pip install -r requirements.txt
```

## Run without the robot

From `Python/`:

```bash
python test_kinematics.py            # checks FK, IK and Jacobian; prints "all kinematics checks passed"
python problem6_quintic_trajectory.py
```

Every problem script below runs without the robot.

Key detection of Problem 11a on a photo taken by the robot camera, from `Python/vision/`:

```bash
python detect_keys.py sample_photo.jpg
```

It prints the match score of each letter, finds all keys of "hello world" and shows the photo with
the keys marked (any key closes the window).

## Problem scripts

| Problem | File (in `Python/`) |
|---------|------|
| 1-2 | `problem1_2_kinematics.py`: DH forward kinematics (stylus and camera), all IK solutions |
| 3 | `problem3_circle_ik.py`: 37 configurations on the circle |
| 4 | stylus Jacobian: `jacobian()` in `MyRobot.py` and the 6x4 version in `problem8_9_condition_torques.py`; camera Jacobian in the report only |
| 5 | in the report only |
| 6 | `problem6_quintic_trajectory.py`: quintic polynomials through the 5 knots |
| 7 | `problem7_actual_path.py`: actual tip path vs. the circle, and the improvement with more knots (writes two PDFs) |
| 8-9 | `problem8_9_condition_torques.py`: condition number and static joint torques (writes two PDFs) |
| 10 | `problem10_dynamics.py`: D, C, g and joint torques along the trajectory (writes a CSV and shows a plot) |
| 11a | `vision/`, see below |

## Run on the robot (Problem 11a)

Hardware: 4-DOF arm with AX-12A Dynamixel servos (protocol 1.0, 1 Mbaud) and a USB serial
adapter, a USB camera and a stylus mounted on link 4.

The joint offsets and limits in `MyRobot.py`, the calibration file and the templates are measured
on our arm and camera; another arm needs steps 1-3 again. The serial port is `SERIAL_PORT` at the
top of `Python/MyRobot.py` (Windows: `COM7`, set yours from Device Manager; Mac/Linux: picked
automatically). The camera index is `CAMERA_INDEX` at the top of
`Python/vision/calibrate_homography.py`.

From `Python/vision/`:

1. `python ../read_angles.py`: motors off, move the arm by hand until the camera sees the whole
   keyboard, and note the angles. Put them in `LOOK_POSE` in `calibrate_homography.py`.
2. `python calibrate_homography.py`: touch 7 keys with the stylus (forward kinematics gives their
   position), then click the same keys in the photo. Saves `H`, the key height and the look pose
   to `calib_homography.npz`, and the photo to `../images/calib_photo.jpg`.
3. `python make_templates.py ../images/calib_photo.jpg`: click each letter once. Saves one template
   per letter and the space bar offset to `templates/`.
4. `python type_hello_world_fast3.py`: place the keyboard until every key is green in the preview,
   press Enter, then click into a text editor before the countdown ends.

Steps 1-3 were done for our setup and their results are included. With the same arm and camera,
redo them only if the key height changes (another keyboard or table) or the camera moves in its mount.

Other scripts in `vision/`: `type_hello_world.py` (slow version), `type_hello_world_fast2.py`
(one photo, but back to the look pose between keys), `click_touch.py` (click a key in the image and
the arm touches it).

## Folder structure

```
README.md
requirements.txt
Python/
  MyRobot.py                    servo comms, FK, IK, Jacobian (shared)
  read_angles.py                read joint angles while moving the arm by hand
  test_kinematics.py            self-checks for the kinematics
  problem1_2_kinematics.py
  problem3_circle_ik.py
  problem6_quintic_trajectory.py
  problem7_actual_path.py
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
    sample_photo.jpg            photo from the look pose, for trying detect_keys.py
```
