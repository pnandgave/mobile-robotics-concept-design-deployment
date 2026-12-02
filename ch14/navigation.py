"""Chapter 14 calculations: control-loop timing, vector field histogram, dynamic window approach,
pure pursuit and Stanley-type path tracking, Kanayama trajectory tracking, nonlinear MPC,
velocity obstacles and closest approach, navigation metrics on the running example's route.
Python 3.13, NumPy, SciPy (BSD licences). Fixed seeds. Every number quoted in Chapter 14 is
printed by this script. Timings are for one core of an Intel Xeon at 2.1 GHz (indicative only).
"""
import math, json, os, sys, time
import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
CH13 = os.path.join(HERE, "..", "ch13"); sys.path.insert(0, CH13)
from plan_lib import warehouse, clearance, grid_search, CSpace, shortcut, to_cell, to_xy, N8, octile
_argv = sys.argv; sys.argv = [sys.argv[0], "none"]
from planning import fillet, vprofile           # Chapter 13 smoothing and speed profile
sys.argv = _argv

OUTD = os.path.join(HERE, "_out"); os.makedirs(OUTD, exist_ok=True)
PART = sys.argv[1] if len(sys.argv) > 1 else "all"
deg = math.pi / 180
out = {}


def p(label, value, unit="", fmt="{:.4g}"):
    print(f"{label:<72s} {fmt.format(value):>12s} {unit}")


def jdump():
    fn = os.path.join(OUTD, "ch14.json")
    old = json.load(open(fn)) if os.path.exists(fn) else {}
    old.update(out); json.dump(old, open(fn, "w"))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# running-example limits
VMAX, ALON, ALAT, ABRAKE = 1.0, 0.5, 1.0, 1.0           # m/s, m/s^2 (R4, R5, Ch 13, R6)
B, VWHEEL = 0.50, 200 / 60 * math.pi * 0.150            # track (m); wheel rim speed at 200 r/min (m/s)
AANG = 2.0                                              # angular acceleration limit, rad/s^2 (assumption)
DT = 0.05                                               # 20 Hz control


def wheel_limit(v, w):
    """Scale (v, w) so that neither wheel exceeds VWHEEL, keeping the curvature."""
    m = max(abs(v + w * B / 2), abs(v - w * B / 2))
    if m > VWHEEL:
        s = VWHEEL / m; return v * s, w * s
    return v, w


def step(x, v, w, dt=DT):
    th = x[2]
    if abs(w) < 1e-9:
        return np.array([x[0] + v * dt * math.cos(th), x[1] + v * dt * math.sin(th), th])
    return np.array([x[0] + v / w * (math.sin(th + w * dt) - math.sin(th)),
                     x[1] - v / w * (math.cos(th + w * dt) - math.cos(th)), wrap(th + w * dt)])


# ======================================================================== reference route (Chapter 13)
def route():
    res = 0.05
    occ, rects = warehouse(res); clr = clearance(occ, res)
    free = clr > 0.30
    infl = np.where(clr <= 0.30, 1.0, np.where(clr <= 1.0, np.exp(-3 * (clr - 0.30)), 0.0))
    A, Bp = (3.0, 10.0), (40.0, 16.8)
    pth, _, _, _, _ = grid_search(free, to_cell(A, res), to_cell(Bp, res), nbrs=N8, heur=octile, cellcost=infl, alpha=2.0)
    P = np.array([to_xy(c, res) for c in pth]); P[0], P[-1] = A, Bp
    Q = shortcut(CSpace(clr > 0.55, res), P)
    F, kap = fillet(Q, 1.0)
    keep = np.r_[True, np.hypot(*np.diff(F, axis=0).T) > 1e-6]     # drop repeated points where arcs meet lines
    F, kap = F[keep], kap[keep]
    v, s, T = vprofile(F, kap)
    return F, kap, v, s, T, clr, rects


# ======================================================================== 14.1 timing
if PART in ("all", "timing"):
    print("=== 14.1 timing ===")
    for f in (5, 10, 20, 50):
        p(f"Distance travelled per control period at 1.0 m/s, {f} Hz", 1000 / f, "mm")
    p("Distance travelled in 100 ms total latency at 1.0 m/s", 100, "mm")
    p("Heading change in 100 ms at 0.5 rad/s", 0.05 / deg, "deg")
    p("Wheel rim speed limit (200 r/min, 150 mm)", VWHEEL, "m/s")
    p("Max yaw rate at v = 1.0 m/s", (VWHEEL - 1.0) / (B / 2), "rad/s")
    p("Max yaw rate at v = 0", VWHEEL / (B / 2), "rad/s")
    p("Stopping distance from 1.0 m/s at 1.0 m/s^2", 1.0 ** 2 / (2 * ABRAKE), "m")

# ======================================================================== 14.2 VFH
SEGS = [((0, 1.5), (12, 1.5)), ((0, -1.5), (12, -1.5)),                       # aisle 3 m wide
        ((2.0, -0.2), (2.6, -0.2)), ((2.6, -0.2), (2.6, 0.6)), ((2.6, 0.6), (2.0, 0.6)), ((2.0, 0.6), (2.0, -0.2))]


def raycast(pose, segs, res_deg=1.0, maxr=10.0):
    out_ = []
    for k in range(int(360 / res_deg)):
        a = pose[2] + k * res_deg * deg; d = np.array([math.cos(a), math.sin(a)]); best = maxr
        for (p0, p1) in segs:
            p0 = np.array(p0, float); e = np.array(p1, float) - p0
            M = np.array([d, -e]).T
            if abs(np.linalg.det(M)) < 1e-12: continue
            t, u = np.linalg.solve(M, p0 - pose[:2])
            if t > 1e-6 and 0 <= u <= 1 and t < best: best = t
        out_.append((k * res_deg * deg, best))
    return out_


if PART in ("all", "vfh"):
    print("=== 14.2 VFH ===")
    pose = np.array([0.0, 0.0, 0.0])
    scan = raycast(pose, SEGS)
    ALPHA = 5                       # sector width, deg
    ns = 360 // ALPHA
    dmax = 3.0; a_, b_ = 1.0, 1.0 / dmax            # m = c^2 (a - b d), zero at d = dmax (c = 1 per beam)
    r_enl = 0.30 + 0.10                             # robot inscribed radius + safety distance (VFH+-style enlargement)
    H = np.zeros(ns)
    for ang, d in scan:
        if d >= dmax: continue
        m = a_ - b_ * d
        gam = math.asin(min(1.0, r_enl / d))        # enlargement angle
        lo, hi = ang - gam, ang + gam
        for k in range(ns):
            c = (k + 0.5) * ALPHA * deg
            if abs(wrap(c - ang)) <= gam:
                H[k] += m
    p("Beams within 3 m", sum(1 for _, d in scan if d < dmax))
    p("Histogram maximum", H.max())
    tau = 1.0
    freeS = H < tau
    p("Threshold", tau); p("Free sectors", int(freeS.sum()))
    # valleys (circular runs of free sectors)
    target = 0.0
    vals = []
    k = 0
    lab = np.zeros(ns, int) - 1; vid = 0
    for k in range(ns):
        if freeS[k] and lab[k] < 0:
            j = k
            while freeS[j % ns] and lab[j % ns] < 0:
                lab[j % ns] = vid; j += 1
            vid += 1
    # merge wrap-around
    if freeS[0] and freeS[-1] and lab[0] != lab[-1]:
        lab[lab == lab[-1]] = lab[0]
    smax = 18                                      # a valley of 18 sectors (90 deg) or more is wide
    best = None
    for v_ in set(lab[lab >= 0]):
        ks = [k for k in range(ns) if lab[k] == v_]
        # order the sectors of this (possibly wrapping) valley
        start = next(k for k in ks if lab[(k - 1) % ns] != v_) if len(ks) < ns else 0
        order = [(start + i) % ns for i in range(len(ks))]
        cs = [wrap((k + 0.5) * ALPHA * deg) for k in order]
        inside = [i for i, c in enumerate(cs) if abs(wrap(c - target)) <= ALPHA * deg / 2]
        if inside and inside[0] >= smax // 2 and len(cs) - 1 - inside[0] >= smax // 2:
            steer = target                                    # target well inside a wide valley
        else:
            # k_n: border sector nearest the target; k_f: smax sectors further in (or the far border)
            n_end = 0 if abs(wrap(cs[0] - target)) <= abs(wrap(cs[-1] - target)) else len(cs) - 1
            f_end = min(n_end + smax, len(cs) - 1) if n_end == 0 else max(n_end - smax, 0)
            steer = wrap(cs[n_end] + 0.5 * wrap(cs[f_end] - cs[n_end]))
        cost = abs(wrap(steer - target))
        vals.append((len(ks), math.degrees(cs[0]), math.degrees(cs[-1]), math.degrees(steer)))
        if best is None or cost < best[0]: best = (cost, steer, len(ks))
    for v_ in sorted(vals, key=lambda r: r[3]):
        print(f"  valley: {v_[0]} sectors from {v_[1]:.1f} to {v_[2]:.1f} deg, candidate steer {v_[3]:.1f} deg")
    p("Chosen steering direction", math.degrees(best[1]), "deg")
    out["vfh"] = {"H": H.tolist(), "tau": tau, "alpha": ALPHA, "scan": scan, "steer": best[1], "segs": SEGS}
    # check: where does a ray in the chosen direction pass the box?
    jdump()

# ======================================================================== 14.3 DWA
OBST_SEGS = [((0, 1.5), (20, 1.5)), ((0, -1.5), (20, -1.5)),
             ((6.0, -1.5), (6.0, -0.3)), ((6.0, -0.3), (7.0, -0.3)), ((7.0, -0.3), (7.0, -1.5)),      # pallet on the right
             ((11.0, 1.5), (11.0, 0.2)), ((11.0, 0.2), (12.0, 0.2)), ((12.0, 0.2), (12.0, 1.5))]      # pallet on the left


def seg_points(segs, step_=0.05):
    pts = []
    for a, b in segs:
        a, b = np.array(a, float), np.array(b, float); n = max(2, int(np.hypot(*(b - a)) / step_))
        pts.extend(a + (b - a) * t for t in np.linspace(0, 1, n))
    return np.array(pts)


def global_path(segs, start, goal, r=0.541, res=0.05, L=20.0, Wd=3.0):
    """A* path on a grid of the corridor, obstacles grown by r, with a clearance cost (Chapter 13)."""
    nx, ny = int(L / res), int(Wd / res)
    occ = np.zeros((ny, nx), bool)
    P = seg_points(segs, res / 2)
    for q in P:
        c, rr = int(q[0] / res), int((q[1] + Wd / 2) / res)
        if 0 <= rr < ny and 0 <= c < nx: occ[rr, c] = True
    from scipy import ndimage
    from scipy.ndimage import binary_fill_holes
    occ = binary_fill_holes(occ) if False else occ
    clr_ = ndimage.distance_transform_edt(~occ) * res
    free = clr_ > r
    cost = np.where(clr_ <= 1.2, np.exp(-3 * (clr_ - r)), 0.0)
    S = (int((start[1] + Wd / 2) / res), int(start[0] / res)); G = (int((goal[1] + Wd / 2) / res), int(goal[0] / res))
    pth, _, _, _, _ = grid_search(free, S, G, nbrs=N8, heur=octile, cellcost=cost, alpha=2.0)
    return np.array([((c + 0.5) * res, (rr + 0.5) * res - Wd / 2) for rr, c in pth])


def dwa_run(goal, start, obst_pts, movers=(), predict=True, Tsim=2.0, dt_c=0.1, steps=400,
            w_head=1.0, w_dist=0.6, w_vel=0.4, r_robot=0.541, record_at=None, gpath=None, look=2.0):
    x = np.array(start, float); v, w = 0.0, 0.0
    ig = 0
    traj = [x.copy()]; mins = []; t = 0.0; snapshot = None
    for it in range(steps):
        if gpath is not None:
            # carrot: point 'look' metres ahead of the closest global-path point
            dd = np.hypot(gpath[:, 0] - x[0], gpath[:, 1] - x[1]); ig = max(ig, int(np.argmin(dd[ig:ig + 200])) + ig)
            j = ig
            while j < len(gpath) - 1 and math.hypot(gpath[j, 0] - x[0], gpath[j, 1] - x[1]) < look: j += 1
            tgt = gpath[j]
        else:
            tgt = goal
        vs = np.arange(max(0.0, v - ALON * dt_c), min(VMAX, v + ALON * dt_c) + 1e-9, 0.025)
        ws = np.arange(max(-2.0, w - AANG * dt_c), min(2.0, w + AANG * dt_c) + 1e-9, 0.05)
        cand = []
        for vc in vs:
            for wc in ws:
                vv, ww = wheel_limit(vc, wc)
                # predict trajectory; dist = arc length travelled before the first collision
                y = x.copy(); dist = 3.0; tt = 0.0; arc = 0.0
                for k in range(int(Tsim / 0.1)):
                    y = step(y, vv, ww, 0.1); tt += 0.1; arc += abs(vv) * 0.1
                    d = np.min(np.hypot(obst_pts[:, 0] - y[0], obst_pts[:, 1] - y[1])) - r_robot
                    for mvr in movers:
                        mp, mv, mr = mvr[:3]
                        q = np.array(mp) + np.array(mv) * ((t + tt) if predict else t)
                        d = min(d, math.hypot(q[0] - y[0], q[1] - y[1]) - r_robot - mr)
                    if d <= 0.05:
                        dist = arc; break
                if dist < 3.0 and vv > math.sqrt(2 * max(dist - 0.05, 0) * ABRAKE):
                    continue                                   # not admissible: cannot stop before the obstacle
                if dist < 3.0 and vv == 0 and False:
                    continue
                head = math.pi - abs(wrap(math.atan2(tgt[1] - y[1], tgt[0] - y[0]) - y[2]))
                cand.append((vv, ww, head, dist, vv))
        if not cand:
            v, w = 0.0, 0.0
        else:
            C = np.array(cand)
            nrm = [(C[:, i] - C[:, i].min()) / max(C[:, i].max() - C[:, i].min(), 1e-9) for i in (2, 3, 4)]
            G = w_head * nrm[0] + w_dist * nrm[1] + w_vel * nrm[2]
            i = int(np.argmax(G)); v, w = C[i, 0], C[i, 1]
            if record_at is not None and abs(x[0] - record_at) < 0.06 and snapshot is None:
                snapshot = {"cand": C.tolist(), "G": G.tolist(), "v0": traj[-1].tolist()}
        for _ in range(int(dt_c / DT)):
            x = step(x, v, w, DT); t += DT
            d_now = np.min(np.hypot(obst_pts[:, 0] - x[0], obst_pts[:, 1] - x[1])) - r_robot
            for mvr in movers:
                mp, mv = mvr[:2]; mr_true = mvr[3] if len(mvr) > 3 else mvr[2]
                q = np.array(mp) + np.array(mv) * t
                d_now = min(d_now, math.hypot(q[0] - x[0], q[1] - x[1]) - r_robot - mr_true)
            mins.append(d_now)
        traj.append(x.copy())
        if math.hypot(goal[0] - x[0], goal[1] - x[1]) < 0.3:
            break
    return np.array(traj), t, min(mins), snapshot


if PART in ("all", "dwa"):
    print("=== 14.3 DWA ===")
    v0, w0, dt_c = 0.8, 0.0, 0.25
    p("Window v min", v0 - ALON * dt_c, "m/s"); p("Window v max", min(VMAX, v0 + ALON * dt_c), "m/s")
    p("Window w min", w0 - AANG * dt_c, "rad/s"); p("Window w max", w0 + AANG * dt_c, "rad/s")
    for d in (0.3, 0.6, 1.0):
        p(f"Admissible speed for {d} m free distance, braking 1.0 m/s^2", math.sqrt(2 * d * ABRAKE), "m/s")
    pts = seg_points(OBST_SEGS)
    t0 = time.perf_counter()
    gp = global_path(OBST_SEGS, (0.5, 0.0), (19.0, 0.0))
    p("Global path length (A* with clearance cost)", float(np.sum(np.hypot(*np.diff(gp, axis=0).T))), "m")
    tr0, T0, dmin0, _ = dwa_run((19.0, 0.0), (0.5, 0.0, 0.0), pts, steps=300)
    p("DWA aimed at the goal only: distance reached", float(tr0[-1, 0]), "m"); p("  time used", T0, "s")
    out["dwa_nogp"] = tr0[:, :2].tolist()
    tr, T, dmin, snap = dwa_run((19.0, 0.0), (0.5, 0.0, 0.0), pts, record_at=5.0, gpath=gp)
    out["dwa_gp"] = gp[::4].tolist()
    p("DWA corridor run: time", T, "s"); p("  path length", float(np.sum(np.hypot(*np.diff(tr[:, :2], axis=0).T))), "m")
    p("  minimum clearance (robot edge to obstacle)", dmin, "m"); p("  compute time (Python)", time.perf_counter() - t0, "s")
    p("  candidates in snapshot window", len(snap["cand"]) if snap else 0)
    out["dwa"] = {"traj": tr.tolist(), "segs": OBST_SEGS, "snap": snap}
    jdump()

# ======================================================================== 14.4 path tracking: pure pursuit, Stanley-type
def nearest_idx(P, x, i0, win=200):
    i1 = min(len(P), i0 + win)
    d = np.hypot(P[i0:i1, 0] - x[0], P[i0:i1, 1] - x[1]); k = int(np.argmin(d)); return i0 + k, d[k]


def cte(P, x, i):
    """Signed cross-track error (left positive) relative to the path segment at i."""
    j = min(i + 1, len(P) - 1); i_ = j - 1
    t = P[j] - P[i_]; t = t / max(np.hypot(*t), 1e-12)
    r = x[:2] - P[i_]
    return t[0] * r[1] - t[1] * r[0], math.atan2(t[1], t[0])


def signed_curv(P):
    th = np.unwrap(np.arctan2(*np.diff(P, axis=0).T[::-1])); ds = np.hypot(*np.diff(P, axis=0).T)
    k = np.r_[np.diff(th) / np.maximum(0.5 * (ds[1:] + ds[:-1]), 1e-9), 0.0]
    return np.r_[k, 0.0]


def track(P, vref, ctrl, x0, Ld=1.0, k_st=1.0, T_end=120.0, alat_reg=False, v0=0.0, noise=None, rng=None):
    x = np.array(x0, float); i = 0; v_cmd = v0; t = 0.0
    KP = signed_curv(P)
    E, X, V, W, LAT = [], [x.copy()], [], [], []
    while t < T_end:
        xt = x                                           # true pose
        if noise is not None:                            # controller sees a noisy pose estimate
            x = xt + np.array([rng.normal(0, noise[0]), rng.normal(0, noise[0]), rng.normal(0, noise[1])])
        i, _ = nearest_idx(P, x, max(0, i - 5))
        e, th_p = cte(P, xt, i)
        vt = max(vref[min(i + 6, len(P) - 1)], 0.05)     # speed planned 0.3 m ahead; creep at the start
        if np.hypot(*(P[-1] - xt[:2])) < 0.05 or (i >= len(P) - 2 and v_cmd < 0.06):
            break
        if ctrl == "pp":
            # look-ahead point at distance Ld along the path
            j = i
            while j < len(P) - 1 and np.hypot(*(P[j] - x[:2])) < Ld: j += 1
            dx, dy = P[j] - x[:2]
            yl = -math.sin(x[2]) * dx + math.cos(x[2]) * dy        # lateral offset in robot frame
            Ld_eff = max(np.hypot(dx, dy), 1e-6)
            kap = 2 * yl / Ld_eff ** 2
        elif ctrl == "stanley":
            # Stanley-type law adapted to a differential drive: desired heading = path heading - atan(k e / (v + v0))
            th_d = th_p - math.atan2(k_st * e, max(v_cmd, 0.0) + 0.3)
            kap = None
        v = min(vt, VMAX)
        if ctrl == "pp":
            w = v * kap
        else:
            w = 3.0 * wrap(th_d - x[2]) + v * KP[i]          # heading feedback + path-curvature feedforward
        # acceleration limits
        v = min(v, v_cmd + ALON * DT); v = max(v, v_cmd - ABRAKE * DT)
        v, w = wheel_limit(v, w); v_cmd = v
        x = step(xt, v, w); t += DT
        E.append(e); X.append(x.copy()); V.append(v); W.append(w); LAT.append(v * w)
    return np.array(X), np.array(E), t, np.array(V), np.array(W), np.array(LAT)


def metrics(X, E, T, clr, LAT, res=0.05):
    cl = [clr[min(int(q[1] / res), clr.shape[0] - 1), min(int(q[0] / res), clr.shape[1] - 1)] for q in X]
    return {"rms": float(np.sqrt(np.mean(E ** 2))), "max": float(np.max(np.abs(E))), "T": T,
            "clr": float(min(cl)), "alat": float(np.max(np.abs(LAT)))}


if PART in ("all", "track"):
    print("=== 14.4 pure pursuit and Stanley ===")
    # hand example
    Ld, yl = 1.0, 0.2
    kap = 2 * yl / Ld ** 2
    p("Pure pursuit: curvature for yL 0.2 m at Ld 1.0 m", kap, "1/m"); p("  radius", 1 / kap, "m")
    p("  yaw rate at 1.0 m/s", 1.0 * kap, "rad/s"); p("  lateral acceleration", 1.0 * kap, "m/s^2")
    alpha = math.asin(yl / Ld); p("  angle to look-ahead point", alpha / deg, "deg")
    e, v, k = 0.3, 1.0, 1.0
    p("Stanley term atan(k e / v) for e 0.3, v 1.0, k 1", math.degrees(math.atan2(k * e, v)), "deg")
    p("Stanley term at v 0.2", math.degrees(math.atan2(k * e, 0.2)), "deg")
    F, kap_p, vref, s, Tref, clr, rects = route()
    p("Reference route length", float(s[-1]), "m"); p("Reference time (speed profile)", Tref, "s")
    res = {}
    for Ld in (0.4, 1.0, 2.0):
        X, E, T, V, W, LAT = track(F, vref, "pp", (F[0, 0], F[0, 1] - 0.3, math.atan2(*(F[1] - F[0])[::-1]) + 10 * deg), Ld=Ld)
        m = metrics(X, E, T, clr, LAT); res[f"pp{Ld}"] = m
        # steady-state errors after the initial transient (from 5 m onwards)
        n5 = int(5.0 / (np.mean(V[V > 0.05]) * DT)) if np.any(V > 0.05) else 0
        m["rms_after"] = float(np.sqrt(np.mean(E[n5:] ** 2))); m["max_after"] = float(np.max(np.abs(E[n5:])))
        p(f"Pure pursuit Ld = {Ld} m: RMS cross-track", m["rms"] * 1000, "mm"); p("  max cross-track", m["max"] * 1000, "mm")
        p("  RMS after first 5 m", m["rms_after"] * 1000, "mm"); p("  max after first 5 m", m["max_after"] * 1000, "mm")
        p("  min clearance (centre, 0.30 m inflation)", m["clr"], "m"); p("  time", T, "s"); p("  peak lateral acceleration", m["alat"], "m/s^2")
        p("  peak lateral acceleration after first 5 m", float(np.max(np.abs(LAT[n5:]))), "m/s^2")
        out[f"pp{Ld}"] = {"X": X[::4, :2].tolist(), "E": E[::4].tolist()}
    X, E, T, V, W, LAT = track(F, vref, "stanley", (F[0, 0], F[0, 1] - 0.3, math.atan2(*(F[1] - F[0])[::-1]) + 10 * deg), k_st=1.0)
    m = metrics(X, E, T, clr, LAT); res["stanley"] = m
    n5 = int(5.0 / (np.mean(V[V > 0.05]) * DT))
    m["rms_after"] = float(np.sqrt(np.mean(E[n5:] ** 2))); m["max_after"] = float(np.max(np.abs(E[n5:])))
    p("Stanley-type: RMS cross-track", m["rms"] * 1000, "mm"); p("  max", m["max"] * 1000, "mm")
    p("  RMS after first 5 m", m["rms_after"] * 1000, "mm"); p("  max after first 5 m", m["max_after"] * 1000, "mm")
    p("  min clearance", m["clr"], "m"); p("  time", T, "s"); p("  peak lateral acceleration", m["alat"], "m/s^2")
    p("  peak lateral acceleration after first 5 m", float(np.max(np.abs(LAT[n5:]))), "m/s^2")
    out["stanley"] = {"X": X[::4, :2].tolist(), "E": E[::4].tolist()}
    out["route"] = {"F": F[::2].tolist(), "rects": rects}
    out["track_res"] = res
    jdump()

# ======================================================================== 14.5 trajectory tracking (Kanayama)
def kanayama(ref, x0, kx, ky, kth, sat=True, vmax=VMAX):
    """ref: array of (t, x, y, th, v, w). Returns poses and errors."""
    x = np.array(x0, float); v_cmd = 0.0
    X, EX, EY, ETH, V, W = [x.copy()], [], [], [], [], []
    for (t, xr, yr, thr, vr, wr) in ref:
        dx, dy = xr - x[0], yr - x[1]; c, s = math.cos(x[2]), math.sin(x[2])
        ex, ey, eth = c * dx + s * dy, -s * dx + c * dy, wrap(thr - x[2])
        v = vr * math.cos(eth) + kx * ex
        w = wr + vr * (ky * ey + kth * math.sin(eth))
        if sat:
            v = min(max(v, v_cmd - ABRAKE * DT), v_cmd + ALON * DT); v = min(max(v, 0.0), vmax)
            v, w = wheel_limit(v, w)
        v_cmd = v
        x = step(x, v, w)
        X.append(x.copy()); EX.append(ex); EY.append(ey); ETH.append(eth); V.append(v); W.append(w)
    return np.array(X), np.array(EX), np.array(EY), np.array(ETH), np.array(V), np.array(W)


def time_ref(F, kap, v):
    """Time-parametrise the filleted path with its speed profile, sampled at DT."""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(F, axis=0).T))]
    th = np.unwrap(np.r_[np.arctan2(*np.diff(F, axis=0).T[::-1]), np.arctan2(*(F[-1] - F[-2])[::-1])])
    vm = np.maximum(0.5 * (v[1:] + v[:-1]), 1e-3); tt = np.r_[0, np.cumsum(np.diff(s) / vm)]
    T = np.arange(0, tt[-1], DT)
    S = np.interp(T, tt, s); X = np.interp(S, s, F[:, 0]); Y = np.interp(S, s, F[:, 1])
    TH = np.interp(S, s, th); Vr = np.interp(T, tt, v); K = np.interp(S, s, kap)
    # sign of curvature from heading change
    dth = np.gradient(TH, S + 1e-9 * np.arange(len(S)))
    Wr = Vr * dth
    return np.c_[T, X, Y, TH, Vr, Wr]


if PART in ("all", "kanayama"):
    print("=== 14.5 trajectory tracking ===")
    for vr in (1.0, 0.5):
        wn, z = 2.0, 1.0
        p(f"Gains for wn 2 rad/s, zeta 1 at vr {vr}: k_y", wn ** 2 / vr ** 2, "1/m^2"); p("  k_theta", 2 * z * wn / vr, "1/m")
    F, kap_p, vref, s, Tref, clr, rects = route()
    ref = time_ref(F, kap_p, vref)
    p("Reference duration", ref[-1, 0], "s")
    x0 = (ref[0, 1], ref[0, 2] - 0.3, ref[0, 3] + 10 * deg)
    KR = {}
    for name, (kx, ky, kth, vm) in {"wn 2, zeta 1": (2.0, 4.0, 4.0, VMAX), "wn 1, zeta 1": (1.0, 1.0, 2.0, VMAX),
                                     "wn 2, zeta 0.3": (2.0, 4.0, 1.2, VMAX), "wn 2, zeta 1, vmax 1.2": (2.0, 4.0, 4.0, 1.2)}.items():
        X, EX, EY, ETH, V, W = kanayama(ref, x0, kx, ky, kth, vmax=vm)
        k1, k10 = int(5.0 / DT), int(10.0 / DT)
        idx = np.where(np.abs(EY[:k10]) > 0.02)[0]; ts = (idx.max() + 1) * DT if len(idx) else 0.0
        KR[name] = {"ey_rms": float(np.sqrt(np.mean(EY[k1:] ** 2))), "ey_max": float(np.max(np.abs(EY[k1:]))),
                    "ex_mean": float(np.mean(EX[k1:])), "ts": ts, "over": float(max(0.0, -EY[:k10].min()))}
        p(f"Kanayama {name}: time for |e_y| to settle below 20 mm", ts, "s")
        p("  overshoot of e_y in first 10 s", KR[name]["over"] * 1000, "mm")
        p("  RMS lateral error after 5 s", KR[name]["ey_rms"] * 1000, "mm"); p("  max lateral error after 5 s", KR[name]["ey_max"] * 1000, "mm")
        p("  mean along-track error after 5 s (lag)", KR[name]["ex_mean"] * 1000, "mm")
        p("  final position error", float(np.hypot(EX[-1], EY[-1])) * 1000, "mm")
        clr_k = min(clr[min(int(q[1] / 0.05), clr.shape[0] - 1), min(int(q[0] / 0.05), clr.shape[1] - 1)] for q in X)
        p("  min clearance of robot centre", clr_k, "m"); p("  peak lateral acceleration after 5 s", float(np.max(np.abs(V[k1:] * W[k1:]))), "m/s^2")
        out[f"kan_{name}"] = {"t": ref[:len(EY):2, 0].tolist(), "ey": EY[::2].tolist(), "eth": ETH[::2].tolist(), "ex": EX[::2].tolist()}
    p("Initial lateral error e_y", 0.3, "m")
    out["kanayama"] = KR
    jdump()

# ======================================================================== 14.6 MPC
def mpc_follow(P, x0, v_nom=1.0, N=12, dt=0.1, wp=10.0, wth=1.0, wdu=0.5, alat=ALAT, vmax=VMAX, v0=1.0):
    """Path-following nonlinear MPC: the reference is re-indexed each step from the closest path point and
    advances at v_nom; speed, lateral acceleration and wheel-speed limits are respected (soft penalties)."""
    S = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    TH = np.unwrap(np.r_[np.arctan2(*np.diff(P, axis=0).T[::-1]), np.arctan2(*(P[-1] - P[-2])[::-1])])
    x = np.array(x0, float); u_prev = np.array([v0, 0.0]); U = np.tile(u_prev, (N, 1))
    X, Vs, Ws, times, D = [x.copy()], [], [], [], []
    k_step = int(round(dt / DT)); i = 0
    while S[-1] - S[i] > 0.3:
        i = i + int(np.argmin(np.hypot(P[i:i + 100, 0] - x[0], P[i:i + 100, 1] - x[1])))
        sj = np.minimum(S[i] + v_nom * dt * np.arange(1, N + 1), S[-1])
        R = np.c_[np.interp(sj, S, P[:, 0]), np.interp(sj, S, P[:, 1]), np.interp(sj, S, TH)]

        def cost(z):
            Uz = z.reshape(N, 2); y = x.copy(); c = 0.0; up = u_prev
            for j in range(N):
                y = step(y, Uz[j, 0], Uz[j, 1], dt)
                c += wp * ((y[0] - R[j, 0]) ** 2 + (y[1] - R[j, 1]) ** 2) + wth * wrap(y[2] - R[j, 2]) ** 2
                c += wdu * np.sum((Uz[j] - up) ** 2); up = Uz[j]
                c += 200.0 * max(0.0, abs(Uz[j, 0] * Uz[j, 1]) - alat) ** 2
                c += 200.0 * max(0.0, abs(Uz[j, 0]) + abs(Uz[j, 1]) * B / 2 - VWHEEL) ** 2
            return c
        z0 = np.vstack([U[1:], U[-1:]]).ravel()
        t0 = time.perf_counter()
        sol = minimize(cost, z0, method="L-BFGS-B", bounds=[(0.0, vmax), (-2.0, 2.0)] * N, options={"maxiter": 60})
        times.append(time.perf_counter() - t0)
        U = sol.x.reshape(N, 2); v, w = U[0]
        v = min(max(v, u_prev[0] - ABRAKE * dt), u_prev[0] + ALON * dt)
        u_prev = np.array([v, w])
        for _ in range(k_step):
            x = step(x, v, w, DT); X.append(x.copy())
            D.append(float(np.min(np.hypot(P[:, 0] - x[0], P[:, 1] - x[1]))))
        Vs.append(v); Ws.append(w)
        if len(Vs) > 400: break
    return np.array(X), np.array(D), np.array(Vs), np.array(Ws), np.array(times)


if PART in ("all", "mpc"):
    print("=== 14.6 MPC ===")
    F, kap_p, vref, s_, Tref, clr, rects = route()
    ic = int(np.argmax(kap_p)); p("Tightest corner radius on route", 1 / kap_p[ic], "m")
    i0, i1 = max(0, ic - 80), min(len(F), ic + 80)
    Fc = F[i0:i1]
    p("Corner segment length", float(np.sum(np.hypot(*np.diff(Fc, axis=0).T))), "m")
    p("Lateral acceleration at 1.0 m/s in the corner", 1.0 ** 2 * kap_p[ic], "m/s^2")
    p("Speed for 1.0 m/s^2 in the corner", math.sqrt(ALAT / kap_p[ic]), "m/s")
    p("Wheel speed at 1.0 m/s on this radius", 1.0 + 1.0 * kap_p[ic] * B / 2, "m/s")
    th0 = math.atan2(*(Fc[1] - Fc[0])[::-1]); x0 = (Fc[0, 0], Fc[0, 1], th0)
    # pure pursuit at a constant 1.0 m/s (no speed profile), starting at speed
    Xp, Ep, Tp, Vp, Wp, Lp = track(Fc, np.ones(len(Fc)), "pp", x0, Ld=1.0, v0=1.0)
    Dp = np.abs(Ep)
    p("Pure pursuit, constant 1.0 m/s: max distance from path", Dp.max() * 1000, "mm")
    p("  max lateral acceleration", float(np.max(np.abs(Lp))), "m/s^2"); p("  min speed", float(Vp[:-20].min()), "m/s")
    p("  time", Tp, "s")
    cl = lambda X: min(clr[min(int(q[1] / 0.05), clr.shape[0] - 1), min(int(q[0] / 0.05), clr.shape[1] - 1)] for q in X)
    p("  min clearance of robot centre to racks", cl(Xp), "m")
    Xm, Dm, Vm, Wm, tm = mpc_follow(Fc, x0)
    p("MPC: min clearance of robot centre to racks", cl(Xm), "m")
    p("MPC: max distance from path", Dm.max() * 1000, "mm"); p("  max lateral acceleration", float(np.max(np.abs(Vm * Wm))), "m/s^2")
    p("  min speed", float(Vm.min()), "m/s"); p("  time", len(Vm) * 0.1, "s")
    p("  median solve time", float(np.median(tm)) * 1000, "ms"); p("  max solve time", float(tm.max()) * 1000, "ms")
    p("  horizon", 12 * 0.1, "s")
    out["mpc"] = {"F": Fc.tolist(), "Xp": Xp[::2, :2].tolist(), "Xm": Xm[::2, :2].tolist(),
                  "Vp": Vp.tolist(), "Vm": Vm.tolist(), "tp": (np.arange(len(Vp)) * DT).tolist()}
    jdump()

# ======================================================================== 14.7 dynamic obstacles
if PART in ("all", "dynamic"):
    print("=== 14.7 dynamic obstacles ===")
    pr, vr_ = np.array([0.0, 0.0]), np.array([1.0, 0.0])
    ph, vh = np.array([6.0, -7.2]), np.array([0.0, 1.2])            # person walking 1.2 m/s (assumption)
    prel, vrel = ph - pr, vh - vr_
    tc = -np.dot(prel, vrel) / np.dot(vrel, vrel); dc = np.hypot(*(prel + vrel * tc))
    p("Closest approach time", tc, "s"); p("  distance", dc, "m")
    R = 0.30 + 0.25                                                   # robot inscribed radius + person radius (assumption)
    for vx in (1.0, 0.8, 0.6, 0.4):
        vrel = vh - np.array([vx, 0.0]); t_ = -np.dot(prel, vrel) / np.dot(vrel, vrel); d_ = np.hypot(*(prel + vrel * t_))
        p(f"Robot at {vx} m/s: CPA time", t_, "s"); p("  CPA distance", d_, "m")
    # velocity obstacle: robot velocities (vx, 0..) inside the cone
    # time to collision with combined radius R when keeping 1.0 m/s
    vrel = vh - vr_
    a = np.dot(vrel, vrel); b = 2 * np.dot(prel, vrel); c = np.dot(prel, prel) - R ** 2
    disc = b * b - 4 * a * c
    ttc = (-b - math.sqrt(disc)) / (2 * a) if disc > 0 else float("inf")
    p("Combined radius", R, "m"); p("Time to collision at 1.0 m/s", ttc, "s")
    # VO cone half angle and apex direction
    d0 = np.hypot(*prel); half = math.asin(R / d0)
    p("VO cone half-angle", half / deg, "deg"); p("  distance to person now", d0, "m")
    # speed to pass behind the person with 0.5 m extra margin
    for vx in np.arange(1.0, 0.0, -0.01):
        vrel = vh - np.array([vx, 0.0]); t_ = -np.dot(prel, vrel) / np.dot(vrel, vrel); d_ = np.hypot(*(prel + vrel * t_))
        if d_ >= R + 0.5:
            p("Highest speed giving CPA >= R + 0.5 m (pass behind)", vx, "m/s"); break
    # DWA with and without prediction, person crossing the corridor
    pts = seg_points([((0, 1.5), (20, 1.5)), ((0, -1.5), (20, -1.5))])
    mover = [((8.5, -5.5), (0.0, 0.6), 0.25)]                       # person emerging from a cross-aisle at 0.6 m/s
    res = {}
    cases = {"snapshot": (False, mover), "predicted": (True, mover),
             "predicted + 0.5 m personal space": (True, [((8.5, -5.5), (0.0, 0.6), 0.75, 0.25)])}
    for name, (pred, mv_) in cases.items():
        tr, T, dmin, _ = dwa_run((19.0, 0.0), (0.5, 0.0, 0.0), pts, movers=mv_, predict=pred, steps=400)
        # clearance to the person's body only
        tt = np.arange(len(tr)) * 0.1
        q = np.array([8.5, -5.5]) + np.outer(tt, [0.0, 0.6])
        dp = float(np.min(np.hypot(tr[:, 0] - q[:, 0], tr[:, 1] - q[:, 1])) - 0.541 - 0.25)
        res[name] = (T, dp)
        p(f"DWA with person, {name}: min clearance to person", dp, "m"); p("  time to goal", T, "s")
        out[f"dwa_person_{name}"] = tr[:, :2].tolist()
    out["vo"] = {"prel": prel.tolist(), "vh": vh.tolist(), "R": R}
    jdump()

# ======================================================================== pose noise, S-curve, docking
if PART in ("all", "noise"):
    print("=== pose noise and path tracking ===")
    F, kap_p, vref, s_, Tref, clr, rects = route()
    x0 = (F[0, 0], F[0, 1], math.atan2(*(F[1] - F[0])[::-1]))
    for Ld in (0.4, 1.0):
        for nz in (None, (0.010, 0.5 * deg)):
            X, E, T, V, W, LAT = track(F, vref, "pp", x0, Ld=Ld, noise=nz, rng=np.random.default_rng(14))
            n5 = int(5.0 / (np.mean(V[V > 0.05]) * DT))
            lab = "no noise" if nz is None else "10 mm, 0.5 deg noise"
            dw = np.diff(W[n5:]) / DT
            p(f"Pure pursuit Ld {Ld}, {lab}: RMS cross-track after 5 m", float(np.sqrt(np.mean(E[n5:] ** 2))) * 1000, "mm")
            p("  RMS yaw-rate command", float(np.sqrt(np.mean(W[n5:] ** 2))), "rad/s")
            p("  RMS change of yaw-rate command per second", float(np.sqrt(np.mean(dw ** 2))), "rad/s^2")
    jdump()

if PART in ("all", "scurve"):
    print("=== jerk-limited speed profile ===")
    v, a, j, L = 1.0, 0.5, 1.0, 20.0
    t_acc = v / a + a / j; d_acc = v * t_acc / 2
    p("S-curve acceleration time 0 to 1.0 m/s (a 0.5, j 1.0)", t_acc, "s"); p("  distance", d_acc, "m")
    p("  jerk phase length", a / j, "s"); p("  speed gained in jerk phases", a * a / j, "m/s")
    p("  total time for 20 m", 2 * t_acc + (L - 2 * d_acc) / v, "s"); p("  trapezoid time for 20 m", L / v + v / a, "s")

if PART in ("all", "dock"):
    print("=== docking ===")
    vr, wn, z = 0.1, 1.0, 1.0
    ky, kth, kx = wn ** 2 / vr ** 2, 2 * z * wn / vr, 1.0
    p("Docking gains at 0.1 m/s: k_y", ky, "1/m^2"); p("  k_theta", kth, "1/m")
    for bias_name, bias in (("white noise only", (0.0, 0.0)), ("plus 5 mm, 0.5 deg calibration bias", (0.005, 0.5 * deg))):
        finals = []
        rng = np.random.default_rng(42)
        for run in range(300):
            # reference: straight approach along +x from x = 0 to the dock face at x = 1.0 m, 0.1 m/s
            x = np.array([0.0, rng.normal(0, 0.03), rng.normal(0, 2 * deg)])     # start errors (assumed)
            t = 0.0
            while x[0] < 1.0:
                meas = x + np.array([rng.normal(0, 0.003), rng.normal(0, 0.003) + bias[0], rng.normal(0, 0.3 * deg) + bias[1]])
                xr = min(vr * t, 1.0)
                dx, dy = xr - meas[0], 0.0 - meas[1]; c, s_ = math.cos(meas[2]), math.sin(meas[2])
                ex, ey, eth = c * dx + s_ * dy, -s_ * dx + c * dy, wrap(0.0 - meas[2])
                v = vr * math.cos(eth) + kx * ex; w = vr * (ky * ey + kth * math.sin(eth))
                v = min(max(v, 0.02), 0.15)
                x = step(x, v, w); t += DT
            finals.append((x[1], x[2]))
        Fl = np.array(finals)
        print(f"  case: {bias_name}")
        p("  lateral error at contact: RMS", float(np.sqrt(np.mean(Fl[:, 0] ** 2))) * 1000, "mm")
        p("  95th percentile |lateral|", float(np.percentile(np.abs(Fl[:, 0]), 95)) * 1000, "mm")
        p("  heading error at contact: RMS", float(np.sqrt(np.mean(Fl[:, 1] ** 2))) / deg, "deg")
        p("  95th percentile |heading|", float(np.percentile(np.abs(Fl[:, 1]), 95)) / deg, "deg")
        p("  runs within 10 mm and 1 deg", 100 * float(np.mean((np.abs(Fl[:, 0]) < 0.010) & (np.abs(Fl[:, 1]) < 1 * deg))), "%")
        out["dock_" + ("noise" if bias[0] == 0 else "bias")] = Fl.tolist()
    jdump()

if PART in ("all", "speedsep"):
    print("=== speed limit from distance to obstacle ===")
    a = ABRAKE
    def vlim(d, tr):
        return max(0.0, -a * tr + math.sqrt((a * tr) ** 2 + 2 * a * d))
    for tr in (0.0, 0.2, 0.4):
        for d in (0.5, 0.8, 1.5):
            p(f"Speed limit, response {tr} s, free distance {d} m", vlim(d, tr), "m/s")
    p("Distance needed to stop from 1.0 m/s with 0.2 s response", 1.0 * 0.2 + 1.0 / (2 * a), "m")
    D_ = np.linspace(0, 3, 121)
    out["speedsep"] = {"d": D_.tolist(), "v": {str(tr): [vlim(d, tr) for d in D_] for tr in (0.0, 0.2, 0.4)}}
    jdump()

# ======================================================================== 14.9 metrics summary
if PART in ("all", "metrics"):
    print("=== 14.9 metrics ===")
    F, kap_p, vref, s, Tref, clr, rects = route()
    path_len = float(s[-1]); straight = math.hypot(40 - 3, 16.8 - 10)
    p("Path length ratio (path / straight line)", path_len / straight)
    # jerk of the speed profile (finite differences in time)
    ref = time_ref(F, kap_p, vref)
    acc = np.gradient(ref[:, 4], DT)
    p("Peak longitudinal acceleration of reference", float(np.max(np.abs(acc))), "m/s^2")
jdump()
