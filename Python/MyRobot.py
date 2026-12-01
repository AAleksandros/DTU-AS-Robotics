"""Shared robot code: serial communication with the four AX-12A servos, and the arm's
forward kinematics, inverse kinematics and Jacobian (Problems 1-4).

Units: lengths in m, angles in degrees, unless a docstring says otherwise.
Joint angle 0 = arm pointing straight up.

Run directly to read the current joint angles:  python MyRobot.py
"""
import glob
import math
import os
import time

import numpy as np
from dynamixel_sdk import PortHandler, PacketHandler

# Serial port of the U2D2 / USB2AX adapter. Windows: check Device Manager -> Ports. Mac/Linux: first USB serial device.
SERIAL_PORT = "COM7" if os.name == "nt" else (sorted(glob.glob("/dev/tty.usbmodem*") + glob.glob("/dev/tty.usbserial*"))
                                              + ["/dev/ttyUSB0"])[0]


def cosd(x_deg):
    """cos of an angle in degrees."""
    return math.cos(math.radians(x_deg))


def sind(x_deg):
    """sin of an angle in degrees."""
    return math.sin(math.radians(x_deg))

# --------------------------- Kinematics (Problems 1-4) ---------------------------
# Link lengths [m] from Figure 1 of the assignment. The real arm differs by a few mm (not modelled).
D1, L2, L3, L4 = 0.05, 0.093, 0.093, 0.05
# Joint zero is the arm pointing straight up; the formulas below measure the shoulder from horizontal.
THETA2_OFFSET = 90.0


def forward_kinematics(q1, q2, q3, q4):
    """Joint angles [deg] -> tool point (x, y, z) [m] at the end of link 4, and pitch [deg].

    Pitch is the angle of link 4 above horizontal (0 = horizontal stylus)."""
    t2 = q2 + THETA2_OFFSET
    r = L2 * cosd(t2) + L3 * cosd(t2 + q3) + L4 * cosd(t2 + q3 + q4)  # horizontal reach from the base axis
    z = D1 + L2 * sind(t2) + L3 * sind(t2 + q3) + L4 * sind(t2 + q3 + q4)
    x = r * cosd(q1)
    y = r * sind(q1)
    pitch = t2 + q3 + q4
    return x, y, z, pitch


def inverse_kinematics(x, y, z, pitch):
    """Tool point (x, y, z) [m] and pitch [deg] -> joint angles [deg], elbow-up solution.

    Assumes the target is in front of the base axis. Raises ValueError if it is out of reach."""
    q1 = math.degrees(math.atan2(y, x))
    r = math.sqrt(x**2 + y**2)
    # Wrist centre: step back from the tool point along link 4
    r_w = r - L4 * cosd(pitch)
    z_w = z - L4 * sind(pitch)
    # Elbow angle from the law of cosines on the shoulder-elbow-wrist triangle
    up = z_w - D1
    D2 = r_w**2 + up**2
    c3 = (D2 - L2**2 - L3**2) / (2 * L2 * L3)
    if abs(c3) > 1:
        raise ValueError("target out of reach")
    t3 = -math.degrees(math.acos(c3))  # negative = elbow-up
    # Shoulder angle: direction to the wrist minus the angle link 3 adds
    up2 = L3 * sind(t3)
    out2 = L2 + L3 * cosd(t3)
    t2 = math.degrees(math.atan2(up, r_w)) - math.degrees(math.atan2(up2, out2))
    # Wrist supplies the remaining pitch
    t4 = pitch - t2 - t3
    return q1, t2 - THETA2_OFFSET, t3, t4


def jacobian(q1, q2, q3, q4):
    """Joint angles [deg] -> 4x4 Jacobian expressed in the arm's vertical plane.

    Rows: tangential, radial, vertical velocity [m/rad] and pitch rate [rad/rad].
    Columns: base, shoulder, elbow, wrist."""
    t2 = q2 + THETA2_OFFSET
    # Joint positions in the arm plane as (radial, vertical)
    shoulder = (0, D1)
    elbow = (L2 * cosd(t2), D1 + L2 * sind(t2))
    wrist = (elbow[0] + L3 * cosd(t2 + q3), elbow[1] + L3 * sind(t2 + q3))
    tool = (wrist[0] + L4 * cosd(t2 + q3 + q4), wrist[1] + L4 * sind(t2 + q3 + q4))
    J = np.zeros((4, 4))
    J[0, 0] = tool[0]  # base rotation moves the tool tangentially by its reach r
    for col, joint in ((1, shoulder), (2, elbow), (3, wrist)):
        dr = tool[0] - joint[0]
        dz = tool[1] - joint[1]
        J[1, col], J[2, col] = -dz, dr  # z × (dr, dz): velocity is perpendicular to the joint-to-tool vector
        J[3, col] = 1  # pitch is the sum of the three pitch joints
    return J


class MyRobot:
    """Connection to the arm. Creating it opens the port, switches the motors on and moves to straight up."""

    # ----------------------------- Constants (AX-12A) -------------------------
    ADDR_MX_TORQUE_ENABLE = 24       # 1 byte
    ADDR_MX_GOAL_POSITION = 30       # 2 bytes
    ADDR_MX_MOVING_SPEED = 32        # 2 bytes
    ADDR_MX_TORQUE_LIMIT = 34        # 2 bytes
    ADDR_MX_PRESENT_POSITION = 36    # 2 bytes

    PROTOCOL_VERSION = 1.0
    BAUDRATE = 1000000
    DEVICENAME = SERIAL_PORT

    TORQUE_ENABLE = 1
    TORQUE_DISABLE = 0
    COMM_SUCCESS = 0
    TICKS_PER_DEG = 1.0 / 0.29        # ≈ 3.448275862 ticks per degree
    DEG_PER_TICK = 0.29
    # Motor angle [deg] that counts as joint angle 0 (arm straight up); 150 is the middle of the motor's range.
    # Calibrated with a spirit level on 10 Nov (the shoulder leaned back ~2.5°). Recalibrate if the arm is rebuilt.
    JOINT_OFFSETS = (150.0, 147.5, 150.0, 150.0)

    DXL_ERRORS = {1: "input voltage", 2: "angle limit", 4: "overheating", 8: "range",
                  16: "checksum", 32: "overload (motor switched itself off; power-cycle the robot)", 64: "instruction"}

    def __init__(self):
        """Open the port, set speed and torque limit, enable the motors and move to (0, 0, 0, 0).

        Sets self.init_status to 1 on success, 0 on failure (the error is printed, not raised)."""
        self.motor_ids = [1, 2, 3, 4]
        # Joint limits [deg]. q2, q3: measured hard stops (10 Nov) q2 [-104, 102], q3 [-141, 118] minus a 5° margin.
        # q4: range used for typing with the camera mount (Problem 11). q1 is limited to ±90° by the cables.
        self.joint_limits = np.array([[-90, 90], [-99, 97], [-136, 113], [-110, 85]])
        self.joint_offsets = np.array(self.JOINT_OFFSETS, dtype=float)
        self.motor_speed = np.array([0.1, 0.1, 0.1, 0.1])   # fraction of max speed, (0, 1]
        self.motor_torque = np.array([1.0, 1.0, 1.0, 1.0])  # fraction of max torque, (0, 1]
        self.init_status = 0

        try:
            self.port_handler = PortHandler(self.DEVICENAME)
            self.packet_handler = PacketHandler(self.PROTOCOL_VERSION)
            if not self.port_handler.openPort():
                raise RuntimeError(f"could not open {self.DEVICENAME}; reconnect the robot or set SERIAL_PORT")
            if not self.port_handler.setBaudRate(self.BAUDRATE):
                raise RuntimeError("could not set the baud rate; reconnect the robot")
            self.set_speed(self.motor_speed)
            self.set_torque_limit(self.motor_torque)
            self.enable_motors()  # must come before move_j, which waits for the joints to arrive
            self.move_j(0, 0, 0, 0)
            self.init_status = 1
        except Exception as e:
            print(f"Initialization error: {e}")

    # ----------------------------- Utilities ----------------------------------
    @classmethod
    def deg_to_ticks(cls, deg):
        """Motor angle [deg] -> position ticks (int)."""
        return int(round(deg * cls.TICKS_PER_DEG))

    @classmethod
    def ticks_to_deg(cls, ticks):
        """Position ticks -> motor angle [deg]."""
        return ticks * cls.DEG_PER_TICK

    def _check_limits_one(self, deg, idx):
        """Return deg if joint idx (0-based) may go there, else raise ValueError."""
        lo, hi = self.joint_limits[idx]
        if not (lo <= deg <= hi):
            raise ValueError(f"Joint {idx + 1}: {deg:.1f}° is outside its limits [{lo}°, {hi}°]")
        return deg

    # --------------------------- Motor I/O wrappers ---------------------------
    @classmethod
    def _err(cls, code):
        """Dynamixel error byte -> readable text."""
        return ", ".join(name for bit, name in cls.DXL_ERRORS.items() if code & bit) or str(code)

    def _write1(self, dxl_id, addr, value):
        """Write one byte to a motor register. Raises IOError on failure."""
        dxl_comm_result, dxl_error = self.packet_handler.write1ByteTxRx(self.port_handler, dxl_id, addr, int(value))
        if dxl_comm_result != self.COMM_SUCCESS or dxl_error != 0:
            raise IOError(f"DXL write1 error id={dxl_id}, addr={addr}, result={dxl_comm_result}, error={self._err(dxl_error)}")

    def _write2(self, dxl_id, addr, value):
        """Write two bytes to a motor register. Raises IOError on failure."""
        dxl_comm_result, dxl_error = self.packet_handler.write2ByteTxRx(self.port_handler, dxl_id, addr, int(value))
        if dxl_comm_result != self.COMM_SUCCESS or dxl_error != 0:
            raise IOError(f"DXL write2 error id={dxl_id}, addr={addr}, result={dxl_comm_result}, error={self._err(dxl_error)}")

    def _read2(self, dxl_id, addr):
        """Read two bytes from a motor register. Raises IOError on failure."""
        value, dxl_comm_result, dxl_error = self.packet_handler.read2ByteTxRx(self.port_handler, dxl_id, addr)
        if dxl_comm_result != self.COMM_SUCCESS or dxl_error != 0:
            raise IOError(f"DXL read2 error id={dxl_id}, addr={addr}, result={dxl_comm_result}, error={self._err(dxl_error)}")
        return value

    # ------------------------------- Speeds/Torque ----------------------------
    def set_speed(self, speeds, overwrite_speeds=True):
        """Set each joint's moving speed as a fraction (0, 1] of max. overwrite_speeds=False: don't store as default."""
        speeds = np.asarray(speeds, dtype=float)
        if overwrite_speeds:
            self.motor_speed = speeds.copy()
        for i, dxl_id in enumerate(self.motor_ids):
            s = float(speeds[i])
            if 0 < s <= 1:
                self._write2(dxl_id, self.ADDR_MX_MOVING_SPEED, int(round(s * 1023)))
            else:
                print("Movement speed out of range, enter value between (0, 1].")

    def set_torque_limit(self, torques):
        """Set each joint's torque limit as a fraction (0, 1] of max."""
        torques = np.asarray(torques, dtype=float)
        self.motor_torque = torques.copy()
        for i, dxl_id in enumerate(self.motor_ids):
            t = float(torques[i])
            if 0 < t <= 1:
                self._write2(dxl_id, self.ADDR_MX_TORQUE_LIMIT, int(round(t * 1023)))
            else:
                print("Torque limit out of range, enter value between (0, 1].")

    # --------------------------------- Power ----------------------------------
    def enable_motors(self):
        """Switch torque on for all joints."""
        for dxl_id in self.motor_ids:
            self._write1(dxl_id, self.ADDR_MX_TORQUE_ENABLE, self.TORQUE_ENABLE)
        print("Dynamixel torque enabled on all motors.")

    def disable_motors(self):
        """Switch torque off for all joints (the arm falls: hold it) and close the port."""
        for dxl_id in self.motor_ids:
            try:
                self._write1(dxl_id, self.ADDR_MX_TORQUE_ENABLE, self.TORQUE_DISABLE)
            except Exception as e:
                print(f"Disable motor {dxl_id} error: {e}")
        try:
            self.port_handler.closePort()
        finally:
            self.init_status = 0
        print("Dynamixels disabled and port closed.")

    # ------------------------------- Telemetry --------------------------------
    def read_joint_angles(self):
        """Measured joint angles [deg] as a numpy array of 4. Raises IOError if a read fails."""
        j_a = np.zeros(4, dtype=float)
        for i, dxl_id in enumerate(self.motor_ids):
            ticks = self._read2(dxl_id, self.ADDR_MX_PRESENT_POSITION)
            j_a[i] = self.ticks_to_deg(ticks) - self.joint_offsets[i]
        return j_a

    # ------------------------------- Motion -----------------------------------
    def move_j(self, j1_deg, j2_deg, j3_deg, j4_deg, wait=True, tol_deg=2.0, poll_period=0.05, timeout_s=10.0):
        """Move to joint angles [deg]. Raises ValueError outside the joint limits.

        wait=True: block until every joint is within tol_deg [deg], or raise TimeoutError after timeout_s [s]."""
        desired = np.array([j1_deg, j2_deg, j3_deg, j4_deg], dtype=float)
        for i in range(4):
            self._check_limits_one(desired[i], i)

        cmd_deg = desired + self.joint_offsets
        for i, dxl_id in enumerate(self.motor_ids):
            self._write2(dxl_id, self.ADDR_MX_GOAL_POSITION, self.deg_to_ticks(cmd_deg[i]))
        if not wait:
            return

        t_end = time.time() + timeout_s
        ja, last_err = None, None
        while True:
            try:
                ja = self.read_joint_angles()
                if np.all(np.abs(ja - desired) < tol_deg):
                    break
            except Exception as e:
                last_err = e  # reads occasionally fail; retry until the timeout
            if time.time() > t_end:
                raise TimeoutError(f"Joints did not reach {np.round(desired, 1)} within {timeout_s} s; "
                                   f"last measured {None if ja is None else np.round(ja, 1)}; last error: {last_err}")
            time.sleep(poll_period)


if __name__ == "__main__":
    robot = MyRobot()
    if robot.init_status:
        print("Joint angles [deg]:", np.round(robot.read_joint_angles(), 1))
        robot.port_handler.closePort()
