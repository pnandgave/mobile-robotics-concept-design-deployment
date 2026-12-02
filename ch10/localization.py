"""Chapter 10 calculations and simulations: dead-reckoning covariance, discrete Bayes filter,
Kalman filter, EKF with landmarks, grid size, Monte Carlo localisation, complementary filter,
trilateration. Python 3 standard library only; fixed random seeds for reproducibility.
Every number quoted in Chapter 10 is printed by this script.
"""
import math, json, os, random
def p(label, value, unit="", fmt="{:.4g}"):
    print(f"{label:<70s} {fmt.format(value):>12s} {unit}")
out = {}
deg = math.pi / 180
B = 0.50

def matmul(A, Bm):
    return [[sum(A[i][k] * Bm[k][j] for k in range(len(Bm))) for j in range(len(Bm[0]))] for i in range(len(A))]
def T(A):
    return [list(r) for r in zip(*A)]
def add(A, Bm):
    return [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(A, Bm)]
def inv2(M):
    a, b, c, d = M[0][0], M[0][1], M[1][0], M[1][1]; det = a * d - b * c
    return [[d / det, -b / det], [-c / det, a / det]]

# ------------------------------------------------------------------ 10.1 dead reckoning covariance
print("=== 10.1 dead-reckoning covariance ===")
kw = 9e-6     # wheel distance variance per metre travelled (m), i.e. 0.3% sigma per metre (assumption)
def dr_prop(total=60.0, step=0.1):
    P = [[0.0] * 3 for _ in range(3)]
    x = y = th = 0.0
    hist = []
    n = int(total / step)
    for i in range(n):
        dsR = dsL = step
        ds = (dsR + dsL) / 2; dth = (dsR - dsL) / B
        a = th + dth / 2
        Fp = [[1, 0, -ds * math.sin(a)], [0, 1, ds * math.cos(a)], [0, 0, 1]]
        Fd = [[0.5 * math.cos(a) - ds / (2 * B) * math.sin(a), 0.5 * math.cos(a) + ds / (2 * B) * math.sin(a)],
              [0.5 * math.sin(a) + ds / (2 * B) * math.cos(a), 0.5 * math.sin(a) - ds / (2 * B) * math.cos(a)],
              [1 / B, -1 / B]]
        Q = [[kw * abs(dsR), 0], [0, kw * abs(dsL)]]
        P = add(matmul(matmul(Fp, P), T(Fp)), matmul(matmul(Fd, Q), T(Fd)))
        x += ds * math.cos(a); y += ds * math.sin(a); th += dth
        hist.append(((i + 1) * step, math.sqrt(P[0][0]), math.sqrt(P[1][1]), math.sqrt(P[2][2]) / deg))
    return hist
h = dr_prop()
for s_ in (10, 30, 60):
    rec = h[int(s_ / 0.1) - 1]
    p(f"After {s_} m: sigma_x (along)", rec[1] * 1000, "mm"); p("  sigma_y (lateral)", rec[2] * 1000, "mm"); p("  sigma_theta", rec[3], "deg")
# Monte Carlo check at 60 m
random.seed(10)
ys = []
for _ in range(2000):
    x = y = th = 0.0
    for i in range(600):
        dsR = 0.1 + random.gauss(0, math.sqrt(kw * 0.1)); dsL = 0.1 + random.gauss(0, math.sqrt(kw * 0.1))
        ds = (dsR + dsL) / 2; dth = (dsR - dsL) / B
        x += ds * math.cos(th + dth / 2); y += ds * math.sin(th + dth / 2); th += dth
    ys.append(y)
my = sum(ys) / len(ys)
p("Monte Carlo lateral sigma at 60 m", math.sqrt(sum((v - my) ** 2 for v in ys) / len(ys)) * 1000, "mm")
out["dr"] = h[::5]

# ------------------------------------------------------------------ 10.3 discrete Bayes filter
print("=== 10.3 discrete Bayes filter ===")
Ncell = 20
doors = {2, 5, 12}
def sense(bel, z):
    new = []
    for i, b in enumerate(bel):
        isdoor = i in doors
        like = (0.8 if isdoor else 0.1) if z == "door" else (0.2 if isdoor else 0.9)
        new.append(b * like)
    s = sum(new); return [v / s for v in new]
def move(bel):
    # move +1 cell with 0.8, stay 0.1, +2 with 0.1 (cyclic corridor for simplicity)
    n = len(bel); new = [0.0] * n
    for i, b in enumerate(bel):
        new[(i + 1) % n] += 0.8 * b; new[i] += 0.1 * b; new[(i + 2) % n] += 0.1 * b
    return new
bel = [1 / Ncell] * Ncell
true = 1
seq = []
steps = []
for k in range(5):
    z = "door" if true in doors else "wall"
    bel = sense(bel, z)
    steps.append((k, true, z, bel[:]))
    best = max(range(Ncell), key=lambda i: bel[i])
    print(f"  step {k}: true cell {true}, sees {z}, most likely {best} with p = {bel[best]:.3f}")
    bel = move(bel); true += 1
out["bayes"] = [(k, t, z, b) for k, t, z, b in steps]

# ------------------------------------------------------------------ 10.4 Kalman 1D
print("=== 10.4 Kalman filter 1D ===")
x, P = 2.0, 0.09
Q, R = 0.01, 0.04
u, z = 1.0, 3.2
xm, Pm = x + u, P + Q
K = Pm / (Pm + R)
xn = xm + K * (z - xm); Pn = (1 - K) * Pm
p("Predicted x", xm, "m"); p("Predicted P", Pm, "m2"); p("Gain K", K)
p("Updated x", xn, "m"); p("Updated P", Pn, "m2"); p("Updated sigma", math.sqrt(Pn), "m")
# steady state
Pss = P
for _ in range(200):
    Pm_ = Pss + Q; Kss = Pm_ / (Pm_ + R); Pss = (1 - Kss) * Pm_
p("Steady-state gain", Kss); p("Steady-state sigma after update", math.sqrt(Pss), "m")
# closed form: Pm^2 - Q Pm - Q R = 0
Pm_cf = (Q + math.sqrt(Q * Q + 4 * Q * R)) / 2
p("Closed-form steady-state predicted P", Pm_cf, "m2"); p("  gain", Pm_cf / (Pm_cf + R))
# simulation of 1D KF
random.seed(3)
xt = 0.0; xe = 0.0; Pe = 0.09; sim = []
for k in range(30):
    xt += 1.0 + random.gauss(0, 0.1)
    xe += 1.0; Pe += Q
    zk = xt + random.gauss(0, 0.2)
    Kk = Pe / (Pe + R); xe += Kk * (zk - xe); Pe *= (1 - Kk)
    sim.append((k + 1, xt, zk, xe, math.sqrt(Pe)))
out["kf1d"] = sim

# ------------------------------------------------------------------ 10.5 EKF with landmarks (running example)
print("=== 10.5 EKF localisation with reflectors ===")
random.seed(7)
dt = 0.1; v = 1.0
LM = [(xx, side) for xx in range(5, 61, 10) for side in (1.5, -1.5)]   # reflectors every 10 m, both sides of 3 m aisle
sig_v_rel, sig_w = 0.01, 0.5 * deg     # odometry noise: 1% of speed per step, yaw rate 0.5 deg/s (assumptions)
sig_r, sig_b = 0.02, 0.3 * deg          # lidar on reflectors (assumption, cf. Ch 9)
maxr = 8.0
def run_ekf(use_lm=True):
    xt = [0.0, 0.0, 0.0]; xe = [0.0, 0.0, 0.0]
    P = [[1e-4, 0, 0], [0, 1e-4, 0], [0, 0, (0.5 * deg) ** 2]]
    hist = []
    for k in range(600):
        w = 0.0 if k < 590 else 0.0
        # truth with noisy realised motion
        vt = v * (1 + random.gauss(0, sig_v_rel)); wt = w + random.gauss(0, sig_w)
        xt = [xt[0] + vt * dt * math.cos(xt[2]), xt[1] + vt * dt * math.sin(xt[2]), xt[2] + wt * dt]
        # prediction with commanded/odometric v, w
        th = xe[2]
        xe = [xe[0] + v * dt * math.cos(th), xe[1] + v * dt * math.sin(th), th + w * dt]
        F = [[1, 0, -v * dt * math.sin(th)], [0, 1, v * dt * math.cos(th)], [0, 0, 1]]
        G = [[dt * math.cos(th), 0], [dt * math.sin(th), 0], [0, dt]]
        M = [[(sig_v_rel * v) ** 2, 0], [0, sig_w ** 2]]
        P = add(matmul(matmul(F, P), T(F)), matmul(matmul(G, M), T(G)))
        nseen = 0
        if use_lm and k % 2 == 0:
            for (lx, ly) in LM:
                dx, dy = lx - xt[0], ly - xt[1]; rt = math.hypot(dx, dy)
                if rt > maxr: continue
                zr = rt + random.gauss(0, sig_r); zb = math.atan2(dy, dx) - xt[2] + random.gauss(0, sig_b)
                ex, ey = lx - xe[0], ly - xe[1]; q = ex * ex + ey * ey; re = math.sqrt(q)
                zh = [re, math.atan2(ey, ex) - xe[2]]
                H = [[-ex / re, -ey / re, 0], [ey / q, -ex / q, -1]]
                Rm = [[sig_r ** 2, 0], [0, sig_b ** 2]]
                S = add(matmul(matmul(H, P), T(H)), Rm)
                Kg = matmul(matmul(P, T(H)), inv2(S))
                inn = [zr - zh[0], (zb - zh[1] + math.pi) % (2 * math.pi) - math.pi]
                xe = [xe[i] + Kg[i][0] * inn[0] + Kg[i][1] * inn[1] for i in range(3)]
                KH = matmul(Kg, H)
                P = matmul([[(1 if i == j else 0) - KH[i][j] for j in range(3)] for i in range(3)], P)
                nseen += 1
        hist.append(((k + 1) * dt * v, xe[0] - xt[0], xe[1] - xt[1], math.sqrt(P[0][0]), math.sqrt(P[1][1]), nseen))
    return hist
ekf = run_ekf(True)
dr_only = run_ekf(False)
def rms(vals): return math.sqrt(sum(v * v for v in vals) / len(vals))
p("EKF RMS lateral error over 60 m", rms([r[2] for r in ekf]) * 1000, "mm")
p("EKF RMS along-track error", rms([r[1] for r in ekf]) * 1000, "mm")
p("EKF mean reported sigma_y", sum(r[4] for r in ekf) / len(ekf) * 1000, "mm")
p("EKF final sigma_y", ekf[-1][4] * 1000, "mm")
p("Dead reckoning final lateral error", dr_only[-1][2] * 1000, "mm")
p("Dead reckoning final sigma_y", dr_only[-1][4] * 1000, "mm")
inside = sum(1 for r in ekf if abs(r[2]) <= 3 * r[4]) / len(ekf)
p("Fraction of steps with lateral error inside 3 sigma", 100 * inside, "%")
out["ekf"] = ekf; out["dr_only"] = dr_only; out["LM"] = LM

# ------------------------------------------------------------------ 10.6 grid size
print("=== 10.6 grid localisation size ===")
for res, ares in ((0.1, 5), (0.05, 2)):
    n = int(60 / res) * int(20 / res) * int(360 / ares)
    p(f"Cells for 60 x 20 m at {res} m and {ares} deg", n)
    p("  memory at 4 bytes per cell", n * 4 / 1e6, "MB")

# ------------------------------------------------------------------ 10.7 Monte Carlo localisation (global)
print("=== 10.7 MCL ===")
random.seed(5)
walls = [((0, 0), (20, 0)), ((20, 0), (20, 10)), ((20, 10), (0, 10)), ((0, 10), (0, 0)),
         ((6, 0), (6, 4)), ((14, 10), (14, 6)), ((9, 5), (11, 5)), ((16, 2), (17.5, 2))]   # partitions, shelf, and a cabinet that breaks the symmetry
def ray(x, y, a, maxd=12.0):
    best = maxd
    dx, dy = math.cos(a), math.sin(a)
    for (x1, y1), (x2, y2) in walls:
        ex, ey = x2 - x1, y2 - y1
        den = dx * ey - dy * ex
        if abs(den) < 1e-12: continue
        t = ((x1 - x) * ey - (y1 - y) * ex) / den
        u = ((x1 - x) * dy - (y1 - y) * dx) / den
        if t > 0 and 0 <= u <= 1 and t < best: best = t
    return best
def inside_free(x, y):
    return 0.2 < x < 19.8 and 0.2 < y < 9.8 and not (5.8 < x < 6.2 and y < 4.2) and not (13.8 < x < 14.2 and y > 5.8) and not (8.8 < x < 11.2 and 4.8 < y < 5.2) and not (15.8 < x < 17.7 and 1.8 < y < 2.2)
beams = [i * 2 * math.pi / 8 for i in range(8)]
sig_z = 0.8       # beam model sigma, inflated relative to the 0.05 m sensor noise (common practice)
Np = 3000
parts = []
while len(parts) < Np:
    x, y = random.uniform(0, 20), random.uniform(0, 10)
    if inside_free(x, y): parts.append([x, y, random.uniform(-math.pi, math.pi)])
truth = [3.0, 2.0, 0.0]
path = [(0.5, 0.0)] * 6 + [(0.0, math.pi / 4)] * 2 + [(0.5, 0.0)] * 10 + [(0.0, -math.pi / 4)] * 2 + [(0.5, 0.0)] * 10
snaps = {0: [p_[:] for p_ in parts]}
errs = []
for k, (ds, dth) in enumerate(path):
    # move truth
    truth = [truth[0] + ds * math.cos(truth[2]), truth[1] + ds * math.sin(truth[2]), truth[2] + dth]
    # move particles with noise
    for p_ in parts:
        d = ds + random.gauss(0, 0.05 + 0.1 * ds); a = dth + random.gauss(0, 0.05 + 0.05 * abs(dth))
        p_[0] += d * math.cos(p_[2]); p_[1] += d * math.sin(p_[2]); p_[2] += a
    z = [ray(truth[0], truth[1], truth[2] + b) + random.gauss(0, 0.05) for b in beams]
    w = []
    for p_ in parts:
        if not inside_free(p_[0], p_[1]):
            w.append(-1e300); continue
        ll = 0.0
        for b, zb in zip(beams, z):
            e = ray(p_[0], p_[1], p_[2] + b) - zb
            ll += math.log(0.9 * math.exp(-0.5 * (e / sig_z) ** 2) / (sig_z * math.sqrt(2 * math.pi)) + 0.1 / 12.0)
        w.append(ll)
    mx = max(w)
    w = [math.exp(l - mx) if l > -1e299 else 0.0 for l in w]
    sw = sum(w); w = [v_ / sw for v_ in w]
    neff = 1 / sum(v_ * v_ for v_ in w)
    # estimate (weighted mean of x, y)
    ex = sum(wi * p_[0] for wi, p_ in zip(w, parts)); ey = sum(wi * p_[1] for wi, p_ in zip(w, parts))
    errs.append((k + 1, math.hypot(ex - truth[0], ey - truth[1]), neff))
    # low-variance resampling
    new = []; r0 = random.uniform(0, 1 / Np); c = w[0]; i = 0
    for m in range(Np):
        U = r0 + m / Np
        while U > c and i < Np - 1:
            i += 1; c += w[i]
        new.append(parts[i][:])
    parts = new
    if k + 1 in (1, 3, 8, 30):
        snaps[k + 1] = [p_[:] for p_ in parts]
for k, e, ne in errs:
    if k in (1, 2, 3, 5, 8, 12, 20, 30):
        print(f"  MCL step {k}: position error {e:.3f} m, Neff before resampling {ne:.0f}")
out["mcl_snaps"] = {str(k): [(q[0], q[1]) for q in v_[::3]] for k, v_ in snaps.items()}
out["mcl_err"] = errs; out["walls"] = walls
out["mcl_truth_final"] = truth

# ------------------------------------------------------------------ 10.8 complementary filter
print("=== 10.8 complementary filter ===")
random.seed(2)
dtc = 0.01; tau = 1.0
alpha = tau / (tau + dtc)
p("Filter coefficient alpha", alpha)
bias = 0.5      # deg/s gyro bias (assumption)
p("Steady-state error from gyro bias (b tau)", bias * tau, "deg")
ramp = math.degrees(math.atan(1 / 12))
th_true = 0.0; th_g = 0.0; th_c = 0.0; cf = []
for k in range(1000):
    t = k * dtc
    th_new = 0.0 if t < 2 else (ramp * min(1.0, (t - 2) / 1.0) if t < 8 else ramp)
    rate = (th_new - th_true) / dtc
    th_true = th_new
    g = rate + bias + random.gauss(0, 0.2)
    a = th_true + random.gauss(0, 2.0)          # accelerometer tilt with vibration noise 2 deg
    th_g += g * dtc
    th_c = alpha * (th_c + g * dtc) + (1 - alpha) * a
    cf.append((t, th_true, a, th_g, th_c))
p("Final gyro-only error after 10 s", cf[-1][3] - cf[-1][1], "deg")
p("Final complementary error", cf[-1][4] - cf[-1][1], "deg")
p("RMS accel-only error (last 2 s)", rms([r[2] - r[1] for r in cf[-200:]]), "deg")
p("RMS complementary error (last 2 s)", rms([r[4] - r[1] for r in cf[-200:]]), "deg")
out["cf"] = cf[::2]

# ------------------------------------------------------------------ 10.9 trilateration
print("=== 10.9 trilateration (Gauss-Newton) ===")
random.seed(4)
anc = [(0, 0), (20, 0), (20, 15), (0, 15)]
tp = (12.0, 5.0)
rngs = [math.hypot(tp[0] - ax, tp[1] - ay) + random.gauss(0, 0.1) for ax, ay in anc]
est = [10.0, 7.5]
for it in range(5):
    H = []; res = []
    for (ax, ay), rm in zip(anc, rngs):
        d = math.hypot(est[0] - ax, est[1] - ay)
        H.append([(est[0] - ax) / d, (est[1] - ay) / d]); res.append(rm - d)
    HtH = [[sum(h[i] * h[j] for h in H) for j in range(2)] for i in range(2)]
    Htr = [sum(h[i] * r_ for h, r_ in zip(H, res)) for i in range(2)]
    dx = [sum(inv2(HtH)[i][j] * Htr[j] for j in range(2)) for i in range(2)]
    est = [est[0] + dx[0], est[1] + dx[1]]
    print(f"  iteration {it+1}: estimate ({est[0]:.3f}, {est[1]:.3f}), step {math.hypot(*dx):.4f} m")
p("Trilateration error", math.hypot(est[0] - tp[0], est[1] - tp[1]) * 1000, "mm")
p("Ranges measured", 0); print("   ", ", ".join(f"{r_:.3f}" for r_ in rngs))
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_out"), exist_ok=True)
json.dump(out, open(os.path.join(os.path.dirname(__file__), "_out", "ch10.json"), "w"))
