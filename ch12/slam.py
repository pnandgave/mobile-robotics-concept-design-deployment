"""Chapter 12 calculations and simulations: EKF-SLAM on the warehouse loop, landmark
initialisation, Mahalanobis gating, 1D and 2D pose-graph optimisation (Gauss-Newton),
point-to-point ICP, closed-form 2D alignment, ATE/RPE, particle-filter SLAM sizing and
loop-closure search-window analysis.
Python 3 with NumPy (BSD licence); fixed random seeds. Every number quoted in Chapter 12
is printed by this script.
"""
import math, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(HERE, "_out"); os.makedirs(OUTD, exist_ok=True)
deg = math.pi / 180
out = {}


def p(label, value, unit="", fmt="{:.4g}"):
    print(f"{label:<72s} {fmt.format(value):>12s} {unit}")


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ======================================================================== route
# Warehouse floor 60 m x 20 m (Ch 11). Central rack block x 10..50, y 6..14.
# Loop: start (5, 3) heading east, 50 m east, 14 m north, 50 m west, 14 m south,
# then 15 m east again so that the start area is seen a second time.
dt, V = 0.1, 1.0
W_TURN = (math.pi / 2) / 3.0          # 90 deg turn in place in 3.0 s
def controls():
    seq = []
    for length in (50, 14, 50, 14):
        seq += [(V, 0.0)] * int(round(length / (V * dt)))
        seq += [(0.0, W_TURN)] * 30
    seq += [(V, 0.0)] * 150
    return seq
U = controls()
p("Route: control steps", len(U)); p("Route: nominal path length", sum(u[0] for u in U) * dt, "m")

LM = [(x, 0.5) for x in range(5, 60, 10)] + [(x, 19.5) for x in range(5, 60, 10)] \
     + [(0.5, 10.0), (59.5, 10.0)] + [(x, 6.0) for x in (20, 30, 40)] + [(x, 14.0) for x in (20, 30, 40)]
LM = np.array(LM, float)
p("Number of reflector landmarks", len(LM))

# ======================================================================== 12.2 EKF-SLAM
print("=== 12.2 EKF-SLAM ===")
sig_v_rel, sig_w = 0.01, 0.5 * deg      # odometry noise, as Ch 10 (assumptions)
sig_r, sig_b = 0.02, 0.3 * deg          # range-bearing on reflectors, as Ch 10 (assumptions)
MAXR = 8.0
Rm = np.diag([sig_r ** 2, sig_b ** 2])


def ekf_slam(seed=12):
    rng = np.random.default_rng(seed)
    xt = np.array([5.0, 3.0, 0.0])
    mu = xt.copy()
    P = np.diag([1e-6, 1e-6, 1e-8])     # start pose defines the map frame
    idx = {}                            # landmark id -> state index
    seen_at = {}                        # landmark id -> distance of first sighting
    hist, snaps = [], {}
    dist = 0.0; closure_step = None
    for k, (v, w) in enumerate(U):
        vt = v * (1 + rng.normal(0, sig_v_rel)); wt = w + rng.normal(0, sig_w)
        xt = np.array([xt[0] + vt * dt * math.cos(xt[2]), xt[1] + vt * dt * math.sin(xt[2]), xt[2] + wt * dt])
        th = mu[2]
        mu[0] += v * dt * math.cos(th); mu[1] += v * dt * math.sin(th); mu[2] = wrap(th + w * dt)
        n = len(mu)
        F = np.eye(n); F[0, 2] = -v * dt * math.sin(th); F[1, 2] = v * dt * math.cos(th)
        G = np.zeros((n, 2)); G[0, 0] = dt * math.cos(th); G[1, 0] = dt * math.sin(th); G[2, 1] = dt
        M = np.diag([(sig_v_rel * v) ** 2, sig_w ** 2])
        P = F @ P @ F.T + G @ M @ G.T
        dist += v * dt
        if k % 2 == 0:
            for j, (lx, ly) in enumerate(LM):
                dx, dy = lx - xt[0], ly - xt[1]; rt = math.hypot(dx, dy)
                if rt > MAXR: continue
                z = np.array([rt + rng.normal(0, sig_r), wrap(math.atan2(dy, dx) - xt[2] + rng.normal(0, sig_b))])
                if j not in idx:
                    # initialise landmark from inverse observation
                    a = mu[2] + z[1]
                    m = np.array([mu[0] + z[0] * math.cos(a), mu[1] + z[0] * math.sin(a)])
                    Gr = np.array([[1, 0, -z[0] * math.sin(a)], [0, 1, z[0] * math.cos(a)]])
                    Gz = np.array([[math.cos(a), -z[0] * math.sin(a)], [math.sin(a), z[0] * math.cos(a)]])
                    n = len(mu)
                    Pmm = Gr @ P[:3, :3] @ Gr.T + Gz @ Rm @ Gz.T
                    Pmx = Gr @ P[:3, :]
                    P = np.block([[P, Pmx.T], [Pmx, Pmm]])
                    mu = np.concatenate([mu, m]); idx[j] = n; seen_at[j] = dist
                    continue
                i = idx[j]
                if closure_step is None and dist > 60 and seen_at[j] < 10:
                    closure_step = k; snaps["closure_lm"] = j
                    snaps["before"] = (mu.copy(), P.copy(), dict(idx), dist)
                ex, ey = mu[i] - mu[0], mu[i + 1] - mu[1]; q = ex * ex + ey * ey; re = math.sqrt(q)
                zh = np.array([re, wrap(math.atan2(ey, ex) - mu[2])])
                n = len(mu); H = np.zeros((2, n))
                H[:, :3] = [[-ex / re, -ey / re, 0], [ey / q, -ex / q, -1]]
                H[:, i:i + 2] = [[ex / re, ey / re], [-ey / q, ex / q]]
                S = H @ P @ H.T + Rm
                K = P @ H.T @ np.linalg.inv(S)
                inn = z - zh; inn[1] = wrap(inn[1])
                mu = mu + K @ inn; mu[2] = wrap(mu[2])
                P = (np.eye(n) - K @ H) @ P
                P = 0.5 * (P + P.T)
        err = mu[:2] - xt[:2]
        hist.append((dist, math.sqrt(P[0, 0] + P[1, 1]), float(np.hypot(*err)), math.sqrt(P[2, 2]) / deg,
                     float(wrap(mu[2] - xt[2]) / deg)))
    snaps["after"] = (mu.copy(), P.copy(), dict(idx), dist)
    return hist, snaps, closure_step, xt


hist, snaps, kc, xt_end = ekf_slam()
H = np.array(hist)
p("Distance at loop closure (first re-sighting of a start landmark)", H[kc, 0], "m")
p("  landmark re-sighted (index)", snaps["closure_lm"]); p("  its true position x", LM[snaps["closure_lm"]][0], "m")
p("  its true position y", LM[snaps["closure_lm"]][1], "m")
p("Robot position sigma just before closure", H[kc - 1, 1] * 1000, "mm")
p("Robot position sigma just after closure", H[kc + 1, 1] * 1000, "mm")
p("Robot position error just before closure", H[kc - 1, 2] * 1000, "mm")
p("Robot position error just after closure", H[kc + 1, 2] * 1000, "mm")
p("Robot heading sigma just before closure", H[kc - 1, 3], "deg")
p("Robot heading sigma just after closure", H[kc + 1, 3], "deg")
p("Maximum robot position sigma during run", H[:, 1].max() * 1000, "mm")
p("Distance at which maximum sigma occurs", H[H[:, 1].argmax(), 0], "m")
p("Robot position error at end", H[-1, 2] * 1000, "mm")
p("Robot position sigma at end", H[-1, 1] * 1000, "mm")
p("Fraction of steps with position error < 3 x sigma", 100 * np.mean(H[:, 2] < 3 * H[:, 1]), "%")


def lm_stats(snap):
    mu, P, idx, _ = snap[:4]
    sig, err = [], []
    for j, i in sorted(idx.items()):
        sig.append(math.sqrt(P[i, i] + P[i + 1, i + 1])); err.append(float(np.hypot(*(mu[i:i + 2] - LM[j]))))
    return np.array(sig), np.array(err)


sb, eb = lm_stats(snaps["before"]); sa, ea = lm_stats(snaps["after"])
p("Landmarks mapped before closure", len(sb))
p("Landmark sigma before closure: min", sb.min() * 1000, "mm"); p("  max", sb.max() * 1000, "mm")
p("Landmark sigma after run: min", sa.min() * 1000, "mm"); p("  max", sa.max() * 1000, "mm")
p("Landmark position error before closure: RMS", math.sqrt(np.mean(eb ** 2)) * 1000, "mm")
p("Landmark position error after run: RMS", math.sqrt(np.mean(ea ** 2)) * 1000, "mm")
for j in range(len(LM)):
    print(f"  LM{j+1:02d} ({LM[j][0]:4.1f},{LM[j][1]:4.1f}) sigma {sb[j]*1000:6.1f} -> {sa[j]*1000:6.1f} mm,"
          f" error {eb[j]*1000:6.1f} -> {ea[j]*1000:6.1f} mm")
p("Largest landmark error / sigma after run", float(np.max(ea / sa)))
p("Largest landmark error / sigma before closure", float(np.max(eb / sb)))
j_max = int(np.argmax(sb))
p("Landmark with largest sigma before closure (index)", j_max)
p("  its sigma before", sb[j_max] * 1000, "mm"); p("  its sigma after", sa[j_max] * 1000, "mm")
# correlation between landmark x-coordinates at the end
mu, Pf, idx, _ = snaps["after"][:4]
ii = [i for _, i in sorted(idx.items())]
D = np.sqrt(np.diag(Pf)); Cr = Pf / np.outer(D, D)
lmx = [i for i in ii]
off = [abs(Cr[a, b]) for a in lmx for b in lmx if a < b]
p("Mean |correlation| between landmark x-coordinates (end)", float(np.mean(off)))
p("Minimum |correlation| between landmark x-coordinates (end)", float(np.min(off)))
p("State dimension at end", len(mu))
out["ekf_hist"] = H[::5].tolist()
out["ekf_closure"] = float(H[kc, 0])
for key in ("before", "after"):
    mu_, P_, idx_, d_ = snaps[key][:4]
    out["ekf_" + key] = [[int(j), float(mu_[i]), float(mu_[i + 1]), P_[i:i + 2, i:i + 2].tolist()] for j, i in sorted(idx_.items())]
order = [0, 1, 2] + [k for _, i in sorted(idx.items()) for k in (i, i + 1)]
out["ekf_corr"] = Cr[np.ix_(order, order)].tolist()     # reordered by landmark number
out["LM"] = LM.tolist()

# cost scaling
for N in (20, 500, 5000):
    n = 3 + 2 * N
    p(f"EKF-SLAM N = {N}: covariance memory (float64)", n * n * 8 / 1e6, "MB")
    p(f"  multiply-adds per update ~ n^2", n * n, "")

# ======================================================================== Example: landmark initialisation
print("=== Example: landmark initialisation ===")
xr = np.array([10.0, 3.0, 0.0]); Pr = np.diag([0.05 ** 2, 0.05 ** 2, (1 * deg) ** 2])
r, ph = 5.0, 30 * deg; Rz = np.diag([0.02 ** 2, (0.3 * deg) ** 2])
a = xr[2] + ph
m = xr[:2] + r * np.array([math.cos(a), math.sin(a)])
Gr = np.array([[1, 0, -r * math.sin(a)], [0, 1, r * math.cos(a)]])
Gz = np.array([[math.cos(a), -r * math.sin(a)], [math.sin(a), r * math.cos(a)]])
A1 = Gr @ Pr @ Gr.T; A2 = Gz @ Rz @ Gz.T; Pm = A1 + A2
p("Landmark x", m[0], "m"); p("Landmark y", m[1], "m")
print("Gr =", Gr.round(4).tolist()); print("Gz =", Gz.round(4).tolist())
print("Gr Pr Gr^T (mm^2) =", (A1 * 1e6).round(2).tolist())
print("Gz R Gz^T  (mm^2) =", (A2 * 1e6).round(3).tolist())
print("P_m (mm^2) =", (Pm * 1e6).round(2).tolist())
p("sigma_mx", math.sqrt(Pm[0, 0]) * 1000, "mm"); p("sigma_my", math.sqrt(Pm[1, 1]) * 1000, "mm")
p("Contribution of robot heading to var(my) (mm^2)", (r * math.cos(a)) ** 2 * (1 * deg) ** 2 * 1e6)
w_, V_ = np.linalg.eigh(Pm)
p("Ellipse semi-axis major (1 sigma)", math.sqrt(w_[1]) * 1000, "mm"); p("  minor", math.sqrt(w_[0]) * 1000, "mm")
p("  major-axis direction", math.degrees(math.atan2(V_[1, 1], V_[0, 1])) % 180, "deg")

# ======================================================================== Example: Mahalanobis gating
print("=== Example: gating ===")
S = np.diag([0.03 ** 2, (0.8 * deg) ** 2])
zhat = {"A": (6.00, 20.0), "B": (6.40, 24.0)}
z = (6.05, 21.0)
for k_, (rh, bh) in zhat.items():
    nu = np.array([z[0] - rh, (z[1] - bh) * deg])
    d2 = float(nu @ np.linalg.inv(S) @ nu)
    p(f"Candidate {k_}: d^2", d2)
from scipy.stats import chi2
p("chi2 gate, 2 dof, 95 %", chi2.ppf(0.95, 2)); p("chi2 gate, 2 dof, 99 %", chi2.ppf(0.99, 2))
p("chi2 gate, 3 dof, 95 %", chi2.ppf(0.95, 3))

# ======================================================================== 12.4 1D pose graph (hand example)
print("=== Example: 1D pose graph ===")
# x0 fixed = 0; odometry x1-x0 = x2-x1 = x3-x2 = 1.0 (sigma 0.1); loop x3-x0 = 2.7 (sigma 0.1)
A = np.array([[1, 0, 0], [-1, 1, 0], [0, -1, 1], [0, 0, 1]], float)
b = np.array([1.0, 1.0, 1.0, 2.7]); Wt = np.diag([1 / 0.01] * 4)
x1d = np.linalg.solve(A.T @ Wt @ A, A.T @ Wt @ b)
print("1D graph, equal weights: x =", x1d.round(4).tolist())
print("  information matrix H =", (A.T @ Wt @ A).tolist())
res = A @ x1d - b
p("  residual of each odometry edge", res[0]); p("  residual of loop edge", res[3])
Wt2 = np.diag([1 / 0.01] * 3 + [1 / 0.0025])
x1d2 = np.linalg.solve(A.T @ Wt2 @ A, A.T @ Wt2 @ b)
print("1D graph, loop sigma 0.05: x =", x1d2.round(4).tolist())
cov1 = np.linalg.inv(A.T @ Wt @ A)
p("  sigma of x3 after optimisation (equal weights)", math.sqrt(cov1[2, 2]))
p("  sigma of x3 from odometry only", math.sqrt(3) * 0.1)
p("  sigma of x2 after optimisation", math.sqrt(cov1[1, 1]))

# ======================================================================== 12.4 2D pose graph on the warehouse loop
print("=== 12.4 2D pose graph ===")
STEP = 0.5     # node spacing, as slam_toolbox minimum_travel_distance default


def compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2])])


def between(a, b):
    c, s = math.cos(a[2]), math.sin(a[2]); dx, dy = b[0] - a[0], b[1] - a[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, wrap(b[2] - a[2])])


def true_nodes():
    poses = [np.array([5.0, 3.0, 0.0])]
    for length in (50, 14, 50, 14):
        for _ in range(int(round(length / STEP))):
            poses.append(compose(poses[-1], np.array([STEP, 0, 0])))
        poses.append(compose(poses[-1], np.array([0, 0, math.pi / 2])))
    for _ in range(int(round(15 / STEP))):
        poses.append(compose(poses[-1], np.array([STEP, 0, 0])))
    return np.array(poses)


TN = true_nodes()
p("Pose-graph nodes", len(TN))
SIG_E = np.array([0.01, 0.01, 0.1 * deg])     # scan-matching edge sigma per 0.5 m (assumption)
SIG_L = np.array([0.02, 0.02, 0.2 * deg])     # loop-closure edge sigma (assumption)


def make_edges(rng, sig_e=SIG_E):
    edges = []
    for i in range(len(TN) - 1):
        zt = between(TN[i], TN[i + 1])
        edges.append((i, i + 1, zt + rng.normal(0, sig_e), np.diag(1 / sig_e ** 2)))
    return edges


def chain(edges):
    X = [TN[0].copy()]
    for (i, j, z, _) in edges:
        X.append(compose(X[-1], z))
    return np.array(X)


def find_loops(Xinit, search=3.0, min_sep=150):
    """Pairs of nodes far apart in the chain but within 'search' metres by the current estimate."""
    pairs = []
    for j in range(len(Xinit)):
        for i in range(0, j - min_sep):
            if np.hypot(*(Xinit[j, :2] - Xinit[i, :2])) < search and np.hypot(*(TN[j, :2] - TN[i, :2])) < 0.3:
                pairs.append((i, j)); break
    return pairs


def gauss_newton(X0, edges, iters=10, tol=1e-6):
    X = X0.copy(); n = len(X); chis = []
    for it in range(iters):
        Hm = np.zeros((3 * n, 3 * n)); bv = np.zeros(3 * n); chi = 0.0
        for (i, j, z, Om) in edges:
            xi, xj = X[i], X[j]
            c, s = math.cos(xi[2]), math.sin(xi[2]); dx, dy = xj[0] - xi[0], xj[1] - xi[1]
            e = between(xi, xj) - z; e[2] = wrap(e[2])
            A_ = np.array([[-c, -s, -s * dx + c * dy], [s, -c, -c * dx - s * dy], [0, 0, -1]])
            B_ = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
            chi += e @ Om @ e
            si, sj = slice(3 * i, 3 * i + 3), slice(3 * j, 3 * j + 3)
            Hm[si, si] += A_.T @ Om @ A_; Hm[si, sj] += A_.T @ Om @ B_
            Hm[sj, si] += B_.T @ Om @ A_; Hm[sj, sj] += B_.T @ Om @ B_
            bv[si] += A_.T @ Om @ e; bv[sj] += B_.T @ Om @ e
        chis.append(chi)
        Hm[:3, :3] += np.eye(3) * 1e12             # anchor the first pose
        dxs = np.linalg.solve(Hm, -bv)
        X = X + dxs.reshape(-1, 3); X[:, 2] = [wrap(t) for t in X[:, 2]]
        if np.max(np.abs(dxs)) < tol:
            break
    # final chi2
    chi = 0.0
    for (i, j, z, Om) in edges:
        e = between(X[i], X[j]) - z; e[2] = wrap(e[2]); chi += e @ Om @ e
    chis.append(chi)
    return X, chis, Hm


def align_umeyama(Xe, Xt):
    """Rigid 2D alignment of estimated positions onto true positions (no scale)."""
    me, mt = Xe.mean(0), Xt.mean(0)
    C = (Xt - mt).T @ (Xe - me)
    U_, _, Vt = np.linalg.svd(C)
    Dg = np.diag([1, np.sign(np.linalg.det(U_ @ Vt))])
    Rr = U_ @ Dg @ Vt
    return (Rr @ (Xe - me).T).T + mt


def ate(Xe, Xt, align=False):
    pe = align_umeyama(Xe[:, :2], Xt[:, :2]) if align else Xe[:, :2]
    return math.sqrt(np.mean(np.sum((pe - Xt[:, :2]) ** 2, 1)))


def rpe(Xe, Xt, d):
    tr, rot = [], []
    for i in range(len(Xt) - d):
        Et = between(Xt[i], Xt[i + d]); Ee = between(Xe[i], Xe[i + d])
        E = between(Et, Ee)                     # relative error  (Et^-1 Ee)
        tr.append(math.hypot(E[0], E[1])); rot.append(abs(E[2]))
    return math.sqrt(np.mean(np.square(tr))), math.sqrt(np.mean(np.square(rot))) / deg


rng = np.random.default_rng(21)
E = make_edges(rng)
X0 = chain(E)
p("Odometry-only end-of-lap position error (node at start revisit)", float(np.hypot(*(X0[-31, :2] - TN[-31, :2]))), "m")
loops = find_loops(X0)
p("Loop-closure pairs found within 3.0 m search", len(loops))
print("  pairs (i, j):", loops[:3], "...", loops[-2:])
LE = []
for (i, j) in loops:
    zt = between(TN[i], TN[j]); LE.append((i, j, zt + rng.normal(0, SIG_L), np.diag(1 / SIG_L ** 2)))
Xopt, chis, Hfin = gauss_newton(X0, E + LE)
p("Gauss-Newton iterations", len(chis) - 1)
print("  chi2 per iteration:", [round(float(c), 1) for c in chis])
p("Number of edges", len(E) + len(LE)); p("Degrees of freedom of residual", 3 * (len(E) + len(LE)) - 3 * (len(TN) - 1))
for lab, X in (("odometry chain", X0), ("optimised graph", Xopt)):
    p(f"ATE RMSE, {lab}, no alignment", ate(X, TN), "m")
    p(f"ATE RMSE, {lab}, after rigid alignment", ate(X, TN, True), "m")
    for d in (1, 20):
        t_, r_ = rpe(X, TN, d)
        p(f"  RPE, {lab}, delta = {d} nodes ({d * STEP} m): trans", t_ * 1000, "mm")
        p(f"  RPE, {lab}, delta = {d} nodes: rot", r_, "deg")
p("Max position error, odometry chain", float(np.max(np.hypot(*(X0[:, :2] - TN[:, :2]).T))), "m")
p("Max position error, optimised", float(np.max(np.hypot(*(Xopt[:, :2] - TN[:, :2]).T))), "m")
# sparsity of information matrix
nz = np.count_nonzero(np.abs(Hfin) > 1e-9)
p("Information matrix size", Hfin.shape[0]); p("  non-zero fraction", 100 * nz / Hfin.size, "%")
out["pg_true"] = TN.tolist(); out["pg_odo"] = X0.tolist(); out["pg_opt"] = Xopt.tolist()
out["pg_loops"] = loops; out["pg_chi"] = [float(c) for c in chis]
out["pg_H_nz"] = [[int(a), int(b)] for a, b in zip(*np.nonzero(np.abs(Hfin[:240, :240]) > 1e-9))]

# Monte Carlo: probability that the loop is found within the 3.0 m search distance
print("=== loop-closure search window, Monte Carlo ===")
mc = {}
for sth in (0.05, 0.1, 0.2, 0.3, 0.5):
    rng = np.random.default_rng(100)
    drift = []
    for _ in range(400):
        Ee = make_edges(rng, np.array([0.01, 0.01, sth * deg]))
        Xc = chain(Ee)
        drift.append(float(np.hypot(*(Xc[-31, :2] - TN[-31, :2]))))
    drift = np.array(drift)
    mc[sth] = (float(np.median(drift)), float(np.percentile(drift, 95)), float(np.mean(drift < 3.0)))
    p(f"sigma_theta {sth} deg/edge: median drift", mc[sth][0], "m")
    p(f"  95th percentile drift", mc[sth][1], "m"); p(f"  P(drift < 3.0 m)", 100 * mc[sth][2], "%")
out["mc"] = {str(k): v for k, v in mc.items()}
# analytic heading sigma after n edges
n_e = 256
p("Heading sigma after 256 edges, 0.1 deg each", 0.1 * math.sqrt(n_e), "deg")
p("Heading sigma after 256 edges, 0.3 deg each", 0.3 * math.sqrt(n_e), "deg")

# ======================================================================== 12.5 ICP
print("=== 12.5 ICP ===")
SEGS = [((0, 0), (10, 0)), ((0, 0), (0, 8)), ((0, 8), (10, 8)), ((10, 0), (10, 2.5)), ((10, 4.5), (10, 8)),
        ((4.0, 3.0), (5.2, 3.0)), ((5.2, 3.0), (5.2, 4.0)), ((5.2, 4.0), (4.0, 4.0)), ((4.0, 4.0), (4.0, 3.0)),
        ((7.0, 6.0), (8.0, 6.0)), ((8.0, 6.0), (8.0, 8.0))]


def raycast(pose, rng, res=1.0, sig=0.01, maxr=20.0):
    pts = []
    a0 = rng.uniform(0, res)            # beam pattern not aligned with the world axes
    for k in range(int(360 / res)):
        a = pose[2] + (a0 + k * res) * deg; dxy = np.array([math.cos(a), math.sin(a)]); best = maxr
        for (p0, p1) in SEGS:
            p0 = np.array(p0, float); p1 = np.array(p1, float); e = p1 - p0
            Mx = np.array([dxy, -e]).T
            if abs(np.linalg.det(Mx)) < 1e-12: continue
            t, u = np.linalg.solve(Mx, p0 - pose[:2])
            if t > 0.05 and 0 <= u <= 1 and t < best: best = t
        if best < maxr:
            rr = best + rng.normal(0, sig)
            b = (a0 + k * res) * deg
            pts.append([rr * math.cos(b), rr * math.sin(b)])
    return np.array(pts)


def icp(src, dst, x0=(0, 0, 0), iters=50, reject=0.5, tol=1e-5):
    """Point-to-point ICP: returns transform (x, y, th) mapping src into dst frame."""
    x, y, th = x0; hist = []
    for it in range(iters):
        c, s = math.cos(th), math.sin(th)
        S_ = src @ np.array([[c, s], [-s, c]]) + [x, y]
        d2 = ((S_[:, None, :] - dst[None, :, :]) ** 2).sum(-1)
        j = d2.argmin(1); dmin = np.sqrt(d2[np.arange(len(S_)), j])
        keep = dmin < reject
        P_, Q_ = S_[keep], dst[j[keep]]
        hist.append((it, float(np.sqrt(np.mean(dmin[keep] ** 2))), int(keep.sum())))
        mp, mq = P_.mean(0), Q_.mean(0)
        Pc, Qc = P_ - mp, Q_ - mq
        dth = math.atan2(np.sum(Pc[:, 0] * Qc[:, 1] - Pc[:, 1] * Qc[:, 0]), np.sum(Pc[:, 0] * Qc[:, 0] + Pc[:, 1] * Qc[:, 1]))
        cd, sd = math.cos(dth), math.sin(dth)
        t = mq - np.array([[cd, -sd], [sd, cd]]) @ mp
        # compose the increment with the current estimate
        x, y = (np.array([[cd, -sd], [sd, cd]]) @ np.array([x, y]) + t)
        th = wrap(th + dth)
        if abs(dth) < tol and np.hypot(*t) < tol:
            break
    return (float(x), float(y), float(th)), hist


rng = np.random.default_rng(5)
A_pose = np.array([2.0, 1.5, 0.0])
rel_good = np.array([0.30, 0.10, 8 * deg])
B_pose = compose(A_pose, rel_good)
scanA = raycast(A_pose, rng); scanB = raycast(B_pose, rng)
p("Scan A points", len(scanA)); p("Scan B points", len(scanB))
est, hg = icp(scanB, scanA)
p("ICP (identity start): iterations", len(hg))
p("  x", est[0], "m"); p("  y", est[1], "m"); p("  theta", est[2] / deg, "deg")
p("  error x", (est[0] - rel_good[0]) * 1000, "mm"); p("  error y", (est[1] - rel_good[1]) * 1000, "mm")
p("  error theta", (est[2] - rel_good[2]) / deg, "deg")
p("  initial RMS residual", hg[0][1] * 1000, "mm"); p("  final RMS residual", hg[-1][1] * 1000, "mm")
p("  pairs kept initially", hg[0][2]); p("  pairs kept finally", hg[-1][2])
out["icp_A"] = scanA.tolist(); out["icp_B"] = scanB.tolist(); out["icp_good"] = [list(est), hg]
# large motion: does ICP from identity still converge?
res_big = []
for ang in (10, 20, 30, 40, 50, 60):
    rel = np.array([0.30, 0.10, ang * deg]); Bp = compose(A_pose, rel)
    sB = raycast(Bp, np.random.default_rng(60 + ang))
    e_, h_ = icp(sB, scanA, iters=100)
    err_t = math.hypot(e_[0] - rel[0], e_[1] - rel[1]); err_r = (e_[2] - rel[2]) / deg
    res_big.append((ang, err_t, err_r, len(h_), h_[-1][1]))
    p(f"ICP from identity, true rotation {ang} deg: position error", err_t * 1000, "mm")
    p(f"  heading error", err_r, "deg"); p("  final RMS residual", h_[-1][1] * 1000, "mm")
out["icp_sweep"] = res_big
# the failure case used in the figure
ang_bad = next((r_[0] for r_ in res_big if abs(r_[2]) > 1.0), None)
p("Smallest tested rotation at which ICP from identity fails", ang_bad if ang_bad else -1, "deg")
if ang_bad:
    relb = np.array([0.30, 0.10, ang_bad * deg]); sBb = raycast(compose(A_pose, relb), np.random.default_rng(60 + ang_bad))
    eb_, hb_ = icp(sBb, scanA, iters=100)
    out["icp_bad"] = [ang_bad, list(eb_), hb_, sBb.tolist()]
    # the same case started from an odometry guess 5 deg away
    eg_, hgg_ = icp(sBb, scanA, x0=(0.3, 0.1, (ang_bad - 5) * deg), iters=100)
    p(f"  same case, start 5 deg from truth: heading error", (eg_[2] - relb[2]) / deg, "deg")
    p("  iterations", len(hgg_))
    out["icp_bad_seeded"] = hgg_

# bare corner: two 4 m walls sampled every 0.05 m, second scan sampled 0.025 m out of step
def walls(off, step=0.05, L=4.0):
    s_ = np.arange(off, L, step); return np.vstack([np.c_[s_, 0 * s_], np.c_[0 * s_, s_]])
th_c = 6 * deg; Rc = np.array([[math.cos(th_c), -math.sin(th_c)], [math.sin(th_c), math.cos(th_c)]])
src_c = (walls(0.025) - np.array([0.2, 0.1])) @ Rc
ec, hc = icp(src_c, walls(0.0), iters=200)
p("Bare corner, point-to-point ICP: heading error", (ec[2] - th_c) / deg, "deg")
p("  position error", math.hypot(ec[0] - 0.2, ec[1] - 0.1) * 1000, "mm"); p("  iterations", len(hc))

# ======================================================================== Example: closed-form alignment
print("=== Example: closed-form 2D alignment ===")
Pp = np.array([[1.0, 0.0], [3.0, 0.0], [3.0, 2.0]])
th_t, t_t = 10 * deg, np.array([0.5, 0.2])
Rt = np.array([[math.cos(th_t), -math.sin(th_t)], [math.sin(th_t), math.cos(th_t)]])
Qp = (Rt @ Pp.T).T + t_t
Qp = np.round(Qp, 3)
print("Q points (rounded to mm):", Qp.tolist())
mp, mq = Pp.mean(0), Qp.mean(0)
print("centroids:", mp.round(4).tolist(), mq.round(4).tolist())
Pc, Qc = Pp - mp, Qp - mq
print("centred P:", Pc.round(4).tolist()); print("centred Q:", Qc.round(4).tolist())
Sx = float(np.sum(Pc[:, 0] * Qc[:, 1] - Pc[:, 1] * Qc[:, 0])); Sd = float(np.sum(Pc[:, 0] * Qc[:, 0] + Pc[:, 1] * Qc[:, 1]))
p("sum cross", Sx); p("sum dot", Sd)
thh = math.atan2(Sx, Sd); p("theta", thh / deg, "deg")
Rh = np.array([[math.cos(thh), -math.sin(thh)], [math.sin(thh), math.cos(thh)]])
th_vec = mq - Rh @ mp; p("tx", th_vec[0], "m"); p("ty", th_vec[1], "m")
resid = (Rh @ Pp.T).T + th_vec - Qp
p("RMS residual", math.sqrt(np.mean(np.sum(resid ** 2, 1))) * 1000, "mm")

# ======================================================================== Example: ATE/RPE by hand
print("=== Example: ATE and RPE ===")
gt = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]], float)
es = np.array([[0, 0], [1.02, 0.01], [2.05, 0.03], [3.04, 0.08], [4.06, 0.10]], float)
e = es - gt
p("ATE RMSE", math.sqrt(np.mean(np.sum(e ** 2, 1))) * 1000, "mm")
print("  squared errors (mm^2):", (np.sum(e ** 2, 1) * 1e6).round(1).tolist())
dg, de = np.diff(gt, axis=0), np.diff(es, axis=0)
re_ = np.hypot(*(de - dg).T)
print("  RPE increments (mm):", (re_ * 1000).round(2).tolist())
p("RPE RMSE (delta = 1, translation only, headings ignored)", math.sqrt(np.mean(re_ ** 2)) * 1000, "mm")
p("Final drift as % of distance", np.hypot(*e[-1]) / 4 * 100, "%")

# ======================================================================== 12.3 particle-filter SLAM sizing
print("=== 12.3 particle filters ===")
grid_MB = 1200 * 400 / 1e6      # 60 x 20 m at 0.05 m, 1 byte per cell (Ch 11)
for M in (30, 100):
    p(f"GMapping-style RBPF, {M} particles x 0.48 MB grid", M * grid_MB, "MB")
for M, N in ((100, 500),):
    p(f"FastSLAM, {M} particles x {N} landmarks x 5 floats", M * N * 5 * 8 / 1e6, "MB")
w = np.array([0.40, 0.25, 0.15, 0.10, 0.05, 0.03, 0.01, 0.01])
p("N_eff of example weights", 1 / np.sum(w ** 2)); p("  sum of weights", w.sum())
p("N_eff threshold for 8 particles (N/2)", 8 / 2)

# ======================================================================== 12.7 visual SLAM depth error
print("=== 12.7 visual SLAM ===")
f_px, Bb, sd = 626.7, 0.050, 0.1
for Z in (1.0, 2.0, 3.0, 5.0):
    p(f"D435i depth sigma at {Z} m (Eq. 9.12)", Z ** 2 * sd / (f_px * Bb) * 1000, "mm")

# ======================================================================== 12.11 running example sizing
print("=== 12.11 running example ===")
beams = round(360 / 0.17)
p("Merged scan beams (two 275 deg scanners trimmed to 360 deg at 0.17 deg)", beams)
p("Scan storage, float32 ranges", beams * 4 / 1000, "kB")
for Ld in (128, 600):
    nodes = Ld / 0.5
    p(f"Mapping drive {Ld} m: nodes at 0.5 m", nodes); p("  stored scans", nodes * beams * 4 / 1e6, "MB")
p("Mapping drive time at 0.5 m/s, 600 m", 600 / 0.5 / 60, "min")
json.dump(out, open(os.path.join(OUTD, "ch12.json"), "w"))
print("json written")
