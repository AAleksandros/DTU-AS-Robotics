"""
Problem 7 - Actual path of the interpolated trajectory vs. the desired circle.

Steps (same order as the explanation):
  1. Circle equation            -> knot positions p
  2. Forward kinematics (P1)    -> where the tip is for given joint angles q
  3. Inverse kinematics (P3)    -> joint angles q at each knot
  4. Jacobian (P4) + P6         -> joint velocities at the knots, quintic polynomials
  5./6. Evaluate q(t), FK, distance to circle
  7. Repeat with more knot points and compare

Run:  python problem7_actual_path.py   (writes p7_path.pdf and p7_error.pdf next to this file)
Units: mm, rad, s.
"""
import os

import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------
# Robot and task data
# ---------------------------------------------------------------
D1, A2, A3, A4 = 50.0, 93.0, 93.0, 50.0       # mm, DH parameters of Problem 1
CENTER = np.array([150.0, 0.0, 120.0])        # circle centre p_c [mm]
R = 32.0                                      # circle radius [mm]
T_TOTAL = 8.0                                 # one revolution in 8 s
SPEED = 27.0                                  # tip speed at the inner knots [mm/s]


# ---------------------------------------------------------------
# 1. Circle: p(phi) = p_c + R [0, cos phi, sin phi]
# ---------------------------------------------------------------
def circle(phi):
    """Point on the desired circle [mm] at angle phi [rad]."""
    return CENTER + R * np.array([0.0, np.cos(phi), np.sin(phi)])


def circle_tangent_velocity(phi, speed):
    """Tip velocity along the circle tangent with the given speed [mm/s]."""
    return speed * np.array([0.0, -np.sin(phi), np.cos(phi)])


# ---------------------------------------------------------------
# 2. Forward kinematics (Problem 1): q -> tip position o_4^0
# ---------------------------------------------------------------
def fk(q):
    """Joint angles q [rad] -> stylus-tip position o_4^0 [mm] (Problem 1)."""
    q1, q2, q3, q4 = q
    beta = q2 + q3 + q4                        # stylus angle
    rho = -(A2 * np.sin(q2) + A3 * np.sin(q2 + q3) + A4 * np.sin(beta))
    x = np.cos(q1) * rho
    y = np.sin(q1) * rho
    z = D1 + A2 * np.cos(q2) + A3 * np.cos(q2 + q3) + A4 * np.cos(beta)
    return np.array([x, y, z])


# ---------------------------------------------------------------
# 3. Inverse kinematics (Problem 3): tip position -> q, stylus horizontal
# ---------------------------------------------------------------
def ik(p):
    """Tip position p [mm] -> joint angles [rad], elbow up, stylus horizontal (Problem 3)."""
    x, y, z = p
    q1 = np.arctan2(y, x)
    rw = np.hypot(x, y) - A4                   # wrist, horizontal distance from shoulder
    zw = z - D1                                # wrist, height above shoulder
    D = (rw**2 + zw**2 - A2**2 - A3**2) / (2 * A2 * A3)
    q3 = -np.arccos(D)                         # elbow-up branch (q3 < 0)
    q2 = np.arctan2(zw, rw) - np.arctan2(A3 * np.sin(q3), A2 + A3 * np.cos(q3)) - np.pi / 2
    q4 = -np.pi / 2 - q2 - q3                  # beta = -90 deg -> stylus horizontal
    return np.array([q1, q2, q3, q4])


# ---------------------------------------------------------------
# 4a. Linear-velocity Jacobian of the stylus (Problem 4, first 3 rows)
# ---------------------------------------------------------------
def jacobian_v(q):
    """Linear-velocity rows (3x4) of the stylus Jacobian [mm/rad] at q [rad] (Problem 4)."""
    q1, q2, q3, q4 = q
    c1, s1 = np.cos(q1), np.sin(q1)
    beta = q2 + q3 + q4
    rho = -(A2 * np.sin(q2) + A3 * np.sin(q2 + q3) + A4 * np.sin(beta))
    h = A2 * np.cos(q2) + A3 * np.cos(q2 + q3) + A4 * np.cos(beta)
    H43 = A3 * np.cos(q2 + q3) + A4 * np.cos(beta)
    P43 = -A3 * np.sin(q2 + q3) - A4 * np.sin(beta)
    return np.array([
        [-s1 * rho, -c1 * h, -c1 * H43, -A4 * c1 * np.cos(beta)],
        [ c1 * rho, -s1 * h, -s1 * H43, -A4 * s1 * np.cos(beta)],
        [ 0.0,       rho,     P43,      -A4 * np.sin(beta)],
    ])


def joint_velocities(q, v_tip):
    """Solve [J_v ; 0 -s_b -s_b -s_b] qdot = [v_tip ; 0]  (stylus stays horizontal)."""
    sb = np.sin(q[1] + q[2] + q[3])
    J_task = np.vstack([jacobian_v(q), [0.0, -sb, -sb, -sb]])
    return np.linalg.solve(J_task, np.append(v_tip, 0.0))


# ---------------------------------------------------------------
# 4b. Quintic polynomial (Problem 6): 6 conditions -> 6 coefficients
# ---------------------------------------------------------------
def quintic_coeffs(q0, qf, v0, vf, T, acc0=0.0, accf=0.0):
    """Coefficients [a0..a5] of q(t) = sum a_j t^j, 0 <= t <= T."""
    a0, a1, a2 = q0, v0, acc0 / 2                      # conditions at t = 0
    M = np.array([[T**3,     T**4,      T**5],          # position at t = T
                  [3 * T**2, 4 * T**3,  5 * T**4],      # velocity at t = T
                  [6 * T,    12 * T**2, 20 * T**3]])    # acceleration at t = T
    b = np.array([qf - a0 - a1 * T - a2 * T**2,
                  vf - a1 - 2 * a2 * T,
                  accf - 2 * a2])
    a3, a4, a5 = np.linalg.solve(M, b)
    return np.array([a0, a1, a2, a3, a4, a5])


def build_trajectory(n_segments):
    """Knots on the circle + one quintic per joint and segment.
    Returns: segment duration T, coeffs[segment, joint, 0..5], knot angles phi."""
    T = T_TOTAL / n_segments
    phis = np.linspace(0.0, 2 * np.pi, n_segments + 1)
    q_knots = [ik(circle(phi)) for phi in phis]                       # step 3
    qd_knots = []
    for k, phi in enumerate(phis):                                    # step 4a
        speed = 0.0 if k in (0, n_segments) else SPEED                # start/end at rest
        qd_knots.append(joint_velocities(q_knots[k], circle_tangent_velocity(phi, speed)))
    coeffs = np.zeros((n_segments, 4, 6))
    for s in range(n_segments):                                       # step 4b
        for j in range(4):
            coeffs[s, j] = quintic_coeffs(q_knots[s][j], q_knots[s + 1][j],
                                          qd_knots[s][j], qd_knots[s + 1][j], T)
    return T, coeffs, phis, q_knots, qd_knots


# ---------------------------------------------------------------
# 5./6. Evaluate the trajectory and measure the distance to the circle
# ---------------------------------------------------------------
def q_at(t, T, coeffs):
    """Joint angles [rad] at time t [s] from the quintic coefficients, segment duration T [s]."""
    n_segments = coeffs.shape[0]
    s = min(int(t // T), n_segments - 1)       # active segment (t = 8 s -> last one)
    tau = t - s * T                            # local time
    powers = tau ** np.arange(6)               # [1, tau, tau^2, ..., tau^5]
    return coeffs[s] @ powers                  # 4 joint angles


def distance_to_circle(p):
    """Distance to the closest point of the circle (plane x = 150)."""
    out_of_plane = p[0] - CENTER[0]
    radial = np.hypot(p[1] - CENTER[1], p[2] - CENTER[2]) - R
    return np.hypot(out_of_plane, radial)


def evaluate(n_segments, n_samples=801):
    """Sample the trajectory with n_segments: returns times [s], tip positions [mm],
    distance to the circle [mm], knot angles [rad] and coefficients."""
    T, coeffs, phis, _, _ = build_trajectory(n_segments)
    t = np.linspace(0.0, T_TOTAL, n_samples)
    P = np.array([fk(q_at(ti, T, coeffs)) for ti in t])
    err = np.array([distance_to_circle(p) for p in P])
    return t, P, err, phis, coeffs


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True)

    # Check 1: coefficients of Problem 6 (should match Table 5, segment A)
    _, coeffs4, _, _, _ = build_trajectory(4)
    print("Segment A coefficients [a0..a5] per joint (compare with Table 5):")
    print(coeffs4[0])

    # Worked example t = 1 s
    q1s = q_at(1.0, 2.0, coeffs4)
    p1s = fk(q1s)
    print("\nt = 1 s: q [deg] =", np.degrees(q1s))
    print("         tip [mm] =", p1s, " distance to circle =", round(distance_to_circle(p1s), 3), "mm")

    # Table: deviation for different numbers of knot points
    print("\nKnots  T[s]  max e[mm]  mean e[mm]  max|x-150|[mm]")
    results = {}
    for n in (4, 8, 12, 36):
        t, P, err, phis, _ = evaluate(n)
        results[n] = (t, P, err, phis)
        print(f"{n + 1:5d} {T_TOTAL / n:5.2f} {err.max():10.3f} {err.mean():11.3f} "
              f"{np.abs(P[:, 0] - 150).max():14.3f}")

    # Figure 1: path in the y-z plane
    phi = np.linspace(0, 2 * np.pi, 400)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(R * np.cos(phi), CENTER[2] + R * np.sin(phi), "--", color="gray", label="Desired circle")
    for n, color, label in ((4, "#2a78d6", "Problem 6: 5 knot points"),
                            (8, "#eb6834", "Improved: 9 knot points")):
        t, P, err, phis = results[n]
        ax.plot(P[:, 1], P[:, 2], color=color, lw=2, label=label)
        K = np.array([circle(p) for p in phis])
        ax.plot(K[:, 1], K[:, 2], "o", color=color)
    ax.set_aspect("equal")
    ax.set_xlabel("y0 [mm]"); ax.set_ylabel("z0 [mm]")
    ax.set_title("Stylus-tip path vs. desired circle (plane x0 = 150 mm)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "p7_path.pdf"))

    # Figure 2: distance to the circle over time
    fig, ax = plt.subplots(figsize=(8, 4))
    for n, color, label in ((4, "#2a78d6", "Problem 6: 5 knot points"),
                            (8, "#eb6834", "Improved: 9 knot points")):
        t, P, err, phis = results[n]
        ax.plot(t, err, color=color, lw=2, label=label)
    ax.set_xlabel("t [s]"); ax.set_ylabel("Distance to circle [mm]")
    ax.set_title("Distance of the stylus tip from the circle")
    ax.set_xlim(0, 8); ax.set_ylim(bottom=0)
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "p7_error.pdf"))

    plt.show()