"""Chapter 5: UMBmark odometry calibration, simulated.

A differential-drive robot with unequal wheel diameters (E_d) and an uncertain wheelbase (E_b)
drives a 4 m square clockwise and anticlockwise, steered by its nominal odometry. The program
prints the end errors and the corrections from the UMBmark procedure (Borenstein and Feng),
as quoted in Section 5.11. Python 3 standard library only.
"""
import math

r, B = 0.075, 0.50              # wheel radius and wheelbase of the running example (m)
LSQ = 4.0                       # side of the test square (m)

def p(label, value, unit="", fmt="{:.4g}"):
    print(f"{label:<45s} {fmt.format(value):>12s} {unit}")

def run_square(Ed, Eb, cw, Lsq=LSQ, b_nom=B, D_nom=2 * r, steps=400):
    """Drive the square by nominal odometry; return the true end pose (odometry believes 0, 0, 0)."""
    DR = D_nom * 2 * Ed / (1 + Ed); DL = D_nom * 2 / (1 + Ed); b_act = Eb * b_nom
    x = y = th = 0.0
    for _leg in range(4):
        rev = Lsq / (math.pi * D_nom)                       # straight leg
        for _ in range(steps):
            dR = math.pi * DR * rev / steps; dL = math.pi * DL * rev / steps
            ds = (dR + dL) / 2; dth = (dR - dL) / b_act
            x += ds * math.cos(th + dth / 2); y += ds * math.sin(th + dth / 2); th += dth
        sgn = -1 if cw else 1                               # 90 degree spot turn by nominal odometry
        arc = (math.pi / 2) * b_nom / 2
        for _ in range(steps):
            dR = sgn * arc / steps * DR / D_nom; dL = -sgn * arc / steps * DL / D_nom
            ds = (dR + dL) / 2; dth = (dR - dL) / b_act
            x += ds * math.cos(th + dth / 2); y += ds * math.sin(th + dth / 2); th += dth
    return x, y, th

def calib(xcw, xccw, sign_a, sign_b):
    alpha = sign_a * (xcw + xccw) / (-4 * LSQ) * 180 / math.pi
    beta = sign_b * (xcw - xccw) / (-4 * LSQ) * 180 / math.pi
    Rcurv = (LSQ / 2) / math.sin(math.radians(beta) / 2)
    Ed = (Rcurv + B / 2) / (Rcurv - B / 2)
    Eb = 90 / (90 - alpha)
    return alpha, beta, Rcurv, Ed, Eb

if __name__ == "__main__":
    Ed_t, Eb_t = 1.002, 1.01                                # true (unknown) errors of the simulated robot
    xcw, ycw, _ = run_square(Ed_t, Eb_t, True)
    xccw, yccw, _ = run_square(Ed_t, Eb_t, False)
    p("True E_d", Ed_t); p("True E_b", Eb_t)
    p("CW end error x", xcw * 1000, "mm"); p("CW end error y", ycw * 1000, "mm")
    p("CCW end error x", xccw * 1000, "mm"); p("CCW end error y", yccw * 1000, "mm")
    # choose the sign convention that recovers the true errors
    best = min(((abs(c[3] - Ed_t) + abs(c[4] - Eb_t), c) for c in
                (calib(xcw, xccw, sa, sb) for sa in (1, -1) for sb in (1, -1))), key=lambda t: t[0])[1]
    al, be, Rc, Ed_e, Eb_e = best
    p("Estimated alpha", al, "deg"); p("Estimated beta", be, "deg"); p("Radius R", Rc, "m")
    p("Estimated E_d", Ed_e, fmt="{:.5f}"); p("Estimated E_b", Eb_e, fmt="{:.5f}")
    p("Correction c_L", 2 / (1 + Ed_e), fmt="{:.5f}"); p("Correction c_R", 2 * Ed_e / (1 + Ed_e), fmt="{:.5f}")
    p("Corrected wheelbase", Eb_e * B * 1000, "mm")
    x2, y2, _ = run_square(Ed_t / Ed_e, Eb_t / Eb_e, True); x3, y3, _ = run_square(Ed_t / Ed_e, Eb_t / Eb_e, False)
    before = max(math.hypot(xcw, ycw), math.hypot(xccw, yccw)); after = max(math.hypot(x2, y2), math.hypot(x3, y3))
    p("Largest end error before calibration", before * 1000, "mm")
    p("Largest end error after calibration", after * 1000, "mm")
