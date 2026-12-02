"""Chapter 13 calculations: configuration space, Bug algorithms, graph search by hand and on the
warehouse map, D* Lite replanning, visibility graph and Voronoi roadmap, cell decomposition,
PRM/RRT/RRT*, potential fields, smoothing and velocity profiles, Dubins paths, hybrid A*,
coverage planning. Every number quoted in Chapter 13 is printed by this script.
Python 3.13, NumPy, SciPy, scikit-image (BSD licences). Fixed random seeds. Timings are for one
core of an Intel Xeon at 2.1 GHz and are indicative only.
"""
import math, json, os, sys, time
import numpy as np
from scipy import ndimage
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from plan_lib import *

OUTD = os.path.join(HERE, "_out"); os.makedirs(OUTD, exist_ok=True)
out = {}
PART = sys.argv[1] if len(sys.argv) > 1 else "all"


def p(label, value, unit="", fmt="{:.4g}"):
    print(f"{label:<72s} {fmt.format(value):>12s} {unit}")


def jdump():
    fn = os.path.join(OUTD, "ch13.json")
    old = json.load(open(fn)) if os.path.exists(fn) else {}
    old.update(out); json.dump(old, open(fn, "w"))


# ======================================================================== 13.1 configuration space
if PART in ("all", "cspace"):
    print("=== 13.1 configuration space ===")
    L, Wd = 0.90, 0.60
    r_ins, r_circ = Wd / 2, math.hypot(L / 2, Wd / 2)
    p("Inscribed radius", r_ins, "m"); p("Circumscribed radius", r_circ, "m")
    for aisle in (1.2, 3.0):
        p(f"Aisle {aisle} m: free C-space width, robot aligned (inscribed)", aisle - 2 * r_ins, "m")
        p(f"Aisle {aisle} m: free C-space width, disc of circumscribed radius", aisle - 2 * r_circ, "m")
    occ, rects = warehouse(0.05)
    clr = clearance(occ, 0.05)
    free_ws = ~occ
    free_cs = clr > r_ins
    p("Warehouse cells (0.05 m)", occ.size)
    p("Free workspace cells", int(free_ws.sum())); p("Free C-space cells (clearance > 0.30 m)", int(free_cs.sum()))
    p("Free C-space cells (clearance > 0.541 m)", int((clr > r_circ).sum()))
    p("Free C-space area, inscribed", free_cs.sum() * 0.0025, "m2")
    # does the narrow aisle survive inflation by r_circ?
    row = int(16.8 / 0.05)
    p("Narrow aisle centre clearance", clr[row, int(40 / 0.05)], "m")
    out["rects"] = rects

# ======================================================================== 13.2 Bug algorithms
if PART in ("all", "bug"):
    print("=== 13.2 Bug algorithms ===")
    D = 10.0; per = 2 * (2 + 3)          # box x 4..6, y -1..2
    hit_to_leave_bug2 = 2 + 2 + 2           # up 2, across 2, down 2 (left-hand boundary following)
    bug2 = 4 + hit_to_leave_bug2 + 4
    back = min(4, per - 4)                  # shortest boundary route from hit point to closest point
    bug1 = 4 + per + back + 4
    p("Bug1 path length", bug1, "m"); p("Bug1 bound D + 1.5 p", D + 1.5 * per, "m")
    p("Bug2 path length", bug2, "m"); p("Bug2 bound D + 0.5 n p (n = 2)", D + 0.5 * 2 * per, "m")

# ======================================================================== 13.3 graph search by hand
HAND = ["........",
        "...#....",
        "...#....",
        "...#....",
        "...#....",
        "........"]
if PART in ("all", "hand"):
    print("=== 13.3 hand-worked grid ===")
    free = np.array([[ch == "." for ch in row] for row in HAND])
    S, G = (3, 1), (3, 6)     # (row, col), row 0 at top as drawn
    pb, eb, tb, seen = bfs(free, S, G)
    p("BFS (4-conn) path cells", len(pb) - 1); p("BFS expansions", eb)
    pd, cd, ed, td, cl_d = grid_search(free, S, G, nbrs=N4, heur=None)
    p("Dijkstra (4-conn) cost", cd); p("Dijkstra expansions", ed)
    pa, ca, ea, ta, cl_a = grid_search(free, S, G, nbrs=N4, heur=manhattan, tie="g")
    p("A* (4-conn, Manhattan, ties to smaller g) cost", ca); p("A* expansions", ea)
    # trace of A* with explicit tie-breaking (larger g first on equal f)
    import heapq
    g = {S: 0}; par = {}; pq = [(manhattan(S, G), 0, S)]; closed = set(); order = []
    while pq:
        f, ng, u = heapq.heappop(pq); gu = -ng
        if u in closed: continue
        closed.add(u); order.append((u, gu, manhattan(u, G), gu + manhattan(u, G)))
        if u == G: break
        for dr, dc, l in N4:
            v = (u[0] + dr, u[1] + dc)
            if 0 <= v[0] < 6 and 0 <= v[1] < 8 and free[v] and v not in closed and gu + 1 < g.get(v, 99):
                g[v] = gu + 1; par[v] = u; heapq.heappush(pq, (gu + 1 + manhattan(v, G), -(gu + 1), v))
    p("A* expansions with tie-break on larger g", len(order))
    for k, (u, gu, hu, fu) in enumerate(order):
        print(f"  expansion {k + 1}: cell {u}, g = {gu}, h = {hu}, f = {fu}")
    path = [G]
    while path[-1] != S: path.append(par[path[-1]])
    print("  path:", path[::-1])
    out["hand"] = {"grid": HAND, "S": S, "G": G, "order": [[list(o[0]), o[1], o[2], o[3]] for o in order],
                   "path": [list(c) for c in path[::-1]], "bfs_seen": np.argwhere(seen).tolist()}
    # 8-connected octile on the same grid
    p8, c8, e8, _, _ = grid_search(free, S, G, nbrs=N8, heur=octile)
    p("A* (8-conn, octile) cost", c8); p("  expansions", e8)

# ======================================================================== 13.3/13.11 warehouse benchmark (grid)
DOCK, PICK, PACK = (3.0, 10.0), (40.0, 16.8), (57.0, 10.0)
if PART in ("all", "grid"):
    print("=== warehouse benchmark: grid planners ===")
    res = 0.05
    occ, rects = warehouse(res); clr = clearance(occ, res)
    free = clr > 0.30
    S, G = to_cell(DOCK, res), to_cell(PICK, res)
    # Nav2-like inflation cost (Ch 11, k = 3, radius 1.0 m), normalised to [0, 1]
    infl = np.where(clr <= 0.30, 1.0, np.where(clr <= 1.0, np.exp(-3 * (clr - 0.30)), 0.0))
    results = {}
    pb, eb, tb, _ = bfs(free, S, G)
    results["BFS (4-connected)"] = (path_length(pb, res), eb, tb, float(min(clr[c] for c in pb)))
    for name, kw in (("Dijkstra (8-connected)", dict(heur=None)),
                     ("A* (octile, ties to smaller g)", dict(heur=octile, tie="g")),
                     ("A* (octile)", dict(heur=octile)),
                     ("Weighted A* (w = 2)", dict(heur=octile, w=2.0)),
                     ("A* with inflation cost", dict(heur=octile, cellcost=infl, alpha=2.0))):
        pth, c, e, t, closed = grid_search(free, S, G, nbrs=N8, **kw)
        results[name] = (path_length(pth, res), e, t, float(min(clr[cc] for cc in pth)))
        if name.startswith("A* (oct"):
            out["astar_path"] = [to_xy(cc, res) for cc in pth[::4]]
            out["astar_closed"] = np.argwhere(closed[::4, ::4]).tolist()
        if name.startswith("Dijkstra"):
            out["dij_closed"] = np.argwhere(closed[::4, ::4]).tolist()
        if name.startswith("A* with"):
            out["costa_path"] = [to_xy(cc, res) for cc in pth[::4]]
    for k, v in results.items():
        p(f"{k}: length", v[0], "m"); p("  expansions", v[1]); p("  time", v[2], "s"); p("  min clearance", v[3], "m")
    out["grid_results"] = results
    p("Straight-line distance dock-pick", math.hypot(PICK[0] - DOCK[0], PICK[1] - DOCK[1]), "m")
    p("Free C-space cells (for share expanded)", int(free.sum()))

# ======================================================================== D* Lite replanning
if PART in ("all", "dstar"):
    print("=== D* Lite ===")
    res = 0.1
    occ, rects = warehouse(res); clr = clearance(occ, res)
    free = clr > 0.30
    S, G = to_cell(DOCK, res), to_cell(PACK, res)
    t0 = time.perf_counter()
    ds = DStarLite(free, S, G); ds.compute(); t_init = time.perf_counter() - t0
    path0 = ds.extract_path(); e_init = ds.exp
    p("D* Lite initial expansions", e_init); p("  initial time", t_init, "s")
    p("  initial path length", path_length(path0, res), "m")
    _, c_a, e_a, t_a, _ = grid_search(free, S, G, nbrs=N8, heur=octile)
    p("A* from dock, same grid: expansions", e_a); p("  cost", c_a * res, "m")
    ys = [to_xy(c, res)[1] for c in path0 if 12 < to_xy(c, res)[0] < 45]
    p("Initial path: mean y in rack section", float(np.mean(ys)), "m")
    # robot drives to x = 20 m along the path, then sees an obstacle
    k = next(i for i, c in enumerate(path0) if to_xy(c, res)[0] >= 20.0)
    s_new = path0[k]
    p("Robot position when change seen x", to_xy(s_new, res)[0], "m"); p("  y", to_xy(s_new, res)[1], "m")
    scen = {"far, full aisle (x 38-40)": (38, 40, 6.6, 9.6),
            "near, full aisle (x 22-24)": (22, 24, 6.6, 9.6),
            "near, pallet in half aisle (x 22-23.2, y 8.2-9.6)": (22, 23.2, 8.2, 9.6)}
    out["dstar"] = {"path0": [to_xy(c, res) for c in path0[::3]], "robot": to_xy(s_new, res), "scen": {}}
    for name, (x0, x1, y0, y1) in scen.items():
        d2 = DStarLite(free, S, G); d2.compute()
        blk = [(r, c) for r in range(int(round(y0 / res)), int(round(y1 / res)))
               for c in range(int(round(x0 / res)), int(round(x1 / res)))]
        free2 = free.copy()
        occ2 = occ.copy()
        for c in blk: occ2[c] = True
        clr2 = clearance(occ2, res); free2 = clr2 > 0.30
        changed = [tuple(c) for c in np.argwhere(free & ~free2)]
        d2.move_to(s_new, S)
        e0 = d2.exp; r0 = d2.reinserts; t0 = time.perf_counter()
        d2.block(changed); d2.compute(); t_re = time.perf_counter() - t0
        path1 = d2.extract_path(); e_re = d2.exp - e0
        _, c_b, e_b, t_b, _ = grid_search(free2, s_new, G, nbrs=N8, heur=octile)
        print(f"  scenario: {name}")
        p("    cells newly blocked in C-space", len(changed))
        p("    D* Lite replanning expansions", e_re); p("    D* Lite key re-insertions", d2.reinserts - r0)
        p("    D* Lite replanning time", t_re, "s")
        p("    A* from scratch expansions", e_b); p("    A* from scratch time", t_b, "s")
        p("    new path length (D* Lite)", path_length(path1, res), "m"); p("    A* cost", c_b * res, "m")
        out["dstar"]["scen"][name] = {"block": [x0, y0, x1, y1], "path1": [to_xy(c, res) for c in path1[::3]],
                                      "e_dstar": e_re, "e_astar": e_b}
jdump()

# ======================================================================== D* Lite, unknown map (free-space assumption)
if PART in ("all", "dstar_unknown"):
    print("=== D* Lite: navigation in an unknown warehouse ===")
    res = 0.2
    occ, rects = warehouse(res); clr = clearance(occ, res)
    truth = clr > 0.30                         # true C-space
    known = np.ones_like(truth)                # robot assumes everything free
    S, G = to_cell(DOCK, res), to_cell(PACK, res)
    RS = int(round(4.0 / res))                 # sensing radius 4 m (assumption)
    rr, cc = np.mgrid[-RS:RS + 1, -RS:RS + 1]; disk = (rr ** 2 + cc ** 2) <= RS ** 2

    def sense(s, known):
        r0, c0 = s
        R = slice(max(0, r0 - RS), min(truth.shape[0], r0 + RS + 1)); C = slice(max(0, c0 - RS), min(truth.shape[1], c0 + RS + 1))
        dk = disk[R.start - r0 + RS:R.stop - r0 + RS, C.start - c0 + RS:C.stop - c0 + RS]
        newly = known[R, C] & ~truth[R, C] & dk
        cells = [(R.start + a, C.start + b) for a, b in np.argwhere(newly)]
        for c in cells: known[c] = False
        return cells

    # D* Lite run
    ds = DStarLite(known, S, G)
    first = sense(S, ds.free); ds.block([]) ; ds.free = ds.free  # sense before first plan
    known_d = ds.free
    ds.compute(); s = S; s_last = S; steps = 0; traj = [s]; replans = 0
    while s != G and steps < 5000:
        path = ds.extract_path()
        s = path[1]; steps += 1; traj.append(s)
        cells = sense(s, np.ones_like(truth))   # what is in range now
        new = [c for c in cells if ds.free[c]]
        if new:
            ds.move_to(s, s_last); s_last = s
            ds.block(new); ds.compute(); replans += 1
        else:
            ds.s_start = s
    e_d = ds.exp
    L_d = path_length(traj, res)
    p("Unknown map, sensing radius", RS * res, "m"); p("  D* Lite steps", steps); p("  replans", replans)
    p("  D* Lite total expansions", e_d); p("  path driven", L_d, "m")
    # repeated A* from scratch
    known2 = np.ones_like(truth); sense(S, known2)
    s = S; steps = 0; e_a = 0; traj2 = [s]; replans2 = 0
    path, _, e, _, _ = grid_search(known2, s, G, nbrs=N8, heur=octile); e_a += e; i = 0
    while s != G and steps < 5000:
        s = path[path.index(s) + 1]; steps += 1; traj2.append(s)
        new = sense(s, known2)
        if new and any(not known2[c] for c in path[path.index(s):]):
            path, _, e, _, _ = grid_search(known2, s, G, nbrs=N8, heur=octile); e_a += e; replans2 += 1
    p("  repeated A*: replans", replans2); p("  repeated A* total expansions", e_a)
    p("  path driven (A*)", path_length(traj2, res), "m")
    # A* replanned whenever anything new is sensed (same trigger as D* Lite)
    known3 = np.ones_like(truth); sense(S, known3)
    s = S; steps = 0; e_a3 = 0; rp3 = 0
    path, _, e, _, _ = grid_search(known3, s, G, nbrs=N8, heur=octile); e_a3 += e
    while s != G and steps < 5000:
        s = path[path.index(s) + 1]; steps += 1
        if sense(s, known3):
            path, _, e, _, _ = grid_search(known3, s, G, nbrs=N8, heur=octile); e_a3 += e; rp3 += 1
    p("  A* on every new observation: replans", rp3); p("  total expansions", e_a3)
    out.setdefault("unknown", {})["e_a3"] = e_a3
    jdump()
    out.setdefault("unknown", {}).update({"traj_d": [to_xy(c, res) for c in traj], "e_d": e_d, "e_a": e_a})
    jdump()

# ======================================================================== 13.4/13.5 roadmaps and cell decomposition
ROOM = (20.0, 12.0)
OBS = [(4, 2, 7, 8), (10, 5, 12, 10), (15, 1, 17, 7)]
RS0, RG0 = np.array([1.0, 1.0]), np.array([19.0, 11.0])
R_INS = 0.30


def seg_hits_rect(a, b, r, eps=1e-9):
    """True if open segment a-b passes through the interior of rectangle r (Liang-Barsky)."""
    x0, y0, x1, y1 = r[0] + eps, r[1] + eps, r[2] - eps, r[3] - eps
    dx, dy = b[0] - a[0], b[1] - a[1]; t0, t1 = 0.0, 1.0
    for pp, q in ((-dx, a[0] - x0), (dx, x1 - a[0]), (-dy, a[1] - y0), (dy, y1 - a[1])):
        if abs(pp) < 1e-15:
            if q < 0: return False
        else:
            t = q / pp
            if pp < 0: t0 = max(t0, t)
            else: t1 = min(t1, t)
            if t0 > t1: return False
    return t1 - t0 > 1e-9


def dist_to_rects(P, rects):
    d = np.full(len(P), np.inf)
    for (x0, y0, x1, y1) in rects:
        dx = np.maximum(np.maximum(x0 - P[:, 0], 0), P[:, 0] - x1)
        dy = np.maximum(np.maximum(y0 - P[:, 1], 0), P[:, 1] - y1)
        d = np.minimum(d, np.hypot(dx, dy))
    W, H = ROOM
    d = np.minimum.reduce([d, P[:, 0], W - P[:, 0], P[:, 1], H - P[:, 1]])
    return d


def poly_clear(P, rects, step=0.02):
    P = np.asarray(P); pts = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(2, int(np.hypot(*(b - a)) / step))
        pts.extend(a + (b - a) * t for t in np.linspace(0, 1, n)[1:])
    return float(dist_to_rects(np.array(pts), rects).min())


if PART in ("all", "roadmap"):
    print("=== 13.4 visibility graph and Voronoi ===")
    import heapq
    grown = [(x0 - R_INS, y0 - R_INS, x1 + R_INS, y1 + R_INS) for (x0, y0, x1, y1) in OBS]
    walls_in = (R_INS, R_INS, ROOM[0] - R_INS, ROOM[1] - R_INS)
    V = [RS0, RG0] + [np.array(c) for (x0, y0, x1, y1) in grown for c in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    V = [v for v in V if walls_in[0] <= v[0] <= walls_in[2] and walls_in[1] <= v[1] <= walls_in[3]]
    E = []
    for i in range(len(V)):
        for j in range(i + 1, len(V)):
            if not any(seg_hits_rect(V[i], V[j], r) for r in grown):
                E.append((i, j, float(np.hypot(*(V[j] - V[i])))))
    adj = {i: [] for i in range(len(V))}
    for i, j, l in E: adj[i].append((j, l)); adj[j].append((i, l))
    dist = {0: 0.0}; par = {}; pq = [(0.0, 0)]; done = set()
    while pq:
        d, u = heapq.heappop(pq)
        if u in done: continue
        done.add(u)
        for v, l in adj[u]:
            if d + l < dist.get(v, np.inf): dist[v] = d + l; par[v] = u; heapq.heappush(pq, (d + l, v))
    path = [1]
    while path[-1] != 0: path.append(par[path[-1]])
    VG = np.array([V[k] for k in path[::-1]])
    p("Visibility graph: vertices", len(V)); p("  edges", len(E)); p("  path length", dist[1], "m")
    p("  min clearance to real obstacles", poly_clear(VG, OBS), "m"); p("  straight-line distance", float(np.hypot(*(RG0 - RS0))), "m")
    out["vis"] = {"V": [v.tolist() for v in V], "E": [[i, j] for i, j, _ in E], "path": VG.tolist(), "obs": OBS, "grown": grown}
    # Voronoi (medial axis of free space)
    from skimage.morphology import medial_axis
    res = 0.05
    nx, ny = int(ROOM[0] / res), int(ROOM[1] / res)
    occ = np.zeros((ny, nx), bool); occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    for (x0, y0, x1, y1) in OBS:
        occ[int(y0 / res):int(y1 / res), int(x0 / res):int(x1 / res)] = True
    skel, dmap = medial_axis(~occ, return_distance=True)
    skel &= (dmap * res > R_INS)
    sk = np.argwhere(skel)
    def attach(pt):
        c = np.array(to_cell(pt, res)); d = np.hypot(*(sk - c).T); order = np.argsort(d)
        for k in order[:200]:
            q = np.array(to_xy(tuple(sk[k]), res))
            if not any(seg_hits_rect(pt, q, r) for r in grown):
                return tuple(sk[k]), q
        return None, None
    sa, qa = attach(RS0); sb, qb = attach(RG0)
    pth, cst, ex, _, _ = grid_search(skel, sa, sb, nbrs=N8, heur=octile, corner_rule=False)
    VP = np.vstack([RS0, qa] + [to_xy(c, res) for c in pth] + [qb, RG0])
    Lv = float(np.sum(np.hypot(*np.diff(VP, axis=0).T)))
    p("Voronoi: skeleton cells", int(skel.sum())); p("  path length", Lv, "m")
    p("  min clearance to real obstacles (incl. connections)", poly_clear(VP, OBS), "m")
    p("  min clearance along skeleton part", poly_clear(np.array([to_xy(c, res) for c in pth]), OBS), "m")
    out["vor"] = {"skel": np.argwhere(skel[::2, ::2]).tolist(), "path": VP[::3].tolist()}

    print("=== 13.5 cell decomposition ===")
    xs = sorted({0.0, ROOM[0]} | {v for r in grown for v in (r[0], r[2])})
    xs = [min(max(x, 0.0), ROOM[0]) for x in xs]
    cells = []
    for xa, xb in zip(xs[:-1], xs[1:]):
        xm = 0.5 * (xa + xb)
        blocks = sorted([(r[1], r[3]) for r in grown if r[0] < xm < r[2]])
        y = 0.0
        for (b0, b1) in blocks + [(ROOM[1], ROOM[1])]:
            if b0 > y + 1e-9: cells.append((xa, y, xb, min(b0, ROOM[1])))
            y = max(y, b1)
    p("Vertical (trapezoidal) decomposition: cells", len(cells))
    adjc = {i: [] for i in range(len(cells))}
    for i, a in enumerate(cells):
        for j, b in enumerate(cells):
            if i < j and abs(a[2] - b[0]) < 1e-9 and min(a[3], b[3]) - max(a[1], b[1]) > 1e-9:
                adjc[i].append(j); adjc[j].append(i)
    nadj = sum(len(v) for v in adjc.values()) // 2
    p("  adjacencies", nadj)
    def cell_of(pt):
        return next(i for i, c in enumerate(cells) if c[0] <= pt[0] <= c[2] and c[1] <= pt[1] <= c[3])
    ca, cb = cell_of(RS0), cell_of(RG0)
    from collections import deque
    q = deque([ca]); parc = {ca: None}
    while q:
        u = q.popleft()
        for v in adjc[u]:
            if v not in parc: parc[v] = u; q.append(v)
    seq = [cb]
    while parc[seq[-1]] is not None: seq.append(parc[seq[-1]])
    seq = seq[::-1]
    pts = [RS0]
    for a, b in zip(seq[:-1], seq[1:]):
        A, B = cells[a], cells[b]
        y0, y1 = max(A[1], B[1]), min(A[3], B[3])
        pts.append(np.array([A[2], 0.5 * (y0 + y1)]))
    pts.append(RG0); CP = np.array(pts)
    p("  cells on channel", len(seq)); p("  path through boundary midpoints, length", float(np.sum(np.hypot(*np.diff(CP, axis=0).T))), "m")
    out["cells"] = {"cells": cells, "seq": seq, "path": CP.tolist()}
    # approximate decomposition: quadtree vs uniform grid at 0.1 m, on a 25.6 m square canvas
    rq = 0.1; N = 256
    occq = np.ones((N, N), bool)
    occq[:int(ROOM[1] / rq), :int(ROOM[0] / rq)] = False
    for (x0, y0, x1, y1) in grown:
        occq[int(y0 / rq):int(np.ceil(y1 / rq)), int(x0 / rq):int(np.ceil(x1 / rq))] = True
    occq[:int(ROOM[1] / rq), :int(ROOM[0] / rq)] |= False
    leaves = [0]
    def quad(r0, c0, n):
        blk = occq[r0:r0 + n, c0:c0 + n]
        if blk.all() or (~blk).all() or n == 1:
            leaves[0] += 1; return
        h = n // 2
        for dr in (0, h):
            for dc in (0, h): quad(r0 + dr, c0 + dc, h)
    quad(0, 0, N)
    p("Quadtree leaves (0.1 m smallest), 25.6 m canvas", leaves[0]); p("Uniform grid cells, same canvas", N * N)
    p("Uniform grid cells, room only", int(ROOM[0] / rq * ROOM[1] / rq))
    jdump()

# ======================================================================== 13.6 sampling-based planners on the warehouse
if PART in ("all", "sampling"):
    print("=== 13.6 sampling-based planners ===")
    res = 0.05
    occ, rects = warehouse(res); clr = clearance(occ, res)
    cs = CSpace(clr > 0.30, res)
    st, gl = np.array(DOCK), np.array(PICK)
    samp = {}
    for n in (500, 1000, 2000):
        L, T, ok = [], [], 0
        for seed in range(20):
            path, c, ne, t, V = prm(cs, st, gl, n, 10, np.random.default_rng(seed))
            T.append(t)
            if path is not None: ok += 1; L.append(c)
        samp[f"PRM n={n}"] = (ok / 20, float(np.median(L)) if L else float("nan"), float(np.median(T)))
        p(f"PRM n = {n}, k = 10: success", 100 * ok / 20, "%"); p("  median length (successful)", samp[f'PRM n={n}'][1], "m")
        p("  median time", samp[f"PRM n={n}"][2], "s")
        if n == 1000:
            out["prm_example"] = {"V": V.tolist(), "path": path.tolist() if path is not None else None}
    L, T, N_, ok = [], [], [], 0
    for seed in range(20):
        path, c, nn, t, V, par, _ = rrt(cs, st, gl, np.random.default_rng(100 + seed), eta=1.0, iters=20000)
        T.append(t); N_.append(nn)
        if path is not None:
            ok += 1; L.append(c)
            if "rrt_example" not in out:
                out["rrt_example"] = {"V": V.tolist(), "par": par.tolist(), "path": path.tolist()}
    samp["RRT"] = (ok / 20, float(np.median(L)), float(np.median(T)))
    p("RRT (eta 1.0 m, 5% goal bias): success", 100 * ok / 20, "%"); p("  median length", samp["RRT"][1], "m")
    p("  median time", samp["RRT"][2], "s"); p("  median tree size", float(np.median(N_)))
    rec = [5000, 10000, 15000, 20000]
    H = []; T = []
    for seed in range(5):
        path, c, nn, t, V, par, hist = rrt(cs, st, gl, np.random.default_rng(200 + seed), eta=2.0, iters=20000,
                                           star=True, gamma=40.0, record=rec)
        H.append([h[1] for h in hist]); T.append(t)
        if seed == 0:
            out["rrtstar_example"] = {"V": V.tolist(), "par": par.tolist(), "path": path.tolist() if path is not None else None}
    H = np.array(H)
    for k, it in enumerate(rec):
        col = H[:, k]; fin = col[np.isfinite(col)]
        p(f"RRT* after {it} iterations: runs with a path", len(fin))
        if len(fin): p("  median cost", float(np.median(fin)), "m")
    p("RRT* median time for 20000 iterations", float(np.median(T)), "s")
    samp["RRT* (20000 it.)"] = (float(np.mean(np.isfinite(H[:, -1]))), float(np.median(H[np.isfinite(H[:, -1]), -1])), float(np.median(T)))
    out["rrtstar_hist"] = {"rec": rec, "H": H.tolist()}
    out["samp"] = samp
    jdump()

# ======================================================================== 13.7 potential fields
if PART in ("all", "potential"):
    print("=== 13.7 potential fields ===")
    ka, kr, rho0 = 0.5, 1.0, 1.0
    x, g = np.array([2.0, 0.0]), np.array([10.0, 0.0])
    Fa = ka * (g - x); rho = 0.6
    Fr = kr * (1 / rho - 1 / rho0) / rho ** 2
    p("Example: attractive force", float(np.hypot(*Fa))); p("  repulsive magnitude", Fr); p("  net along x (obstacle ahead)", Fa[0] - Fr)

    def segs_dist(P, segs):
        best, bvec = np.inf, None
        for a, b in segs:
            a, b = np.array(a, float), np.array(b, float); ab = b - a
            t = np.clip(np.dot(P - a, ab) / np.dot(ab, ab), 0, 1); q = a + t * ab
            d = np.hypot(*(P - q))
            if d < best: best, bvec = d, (P - q) / max(d, 1e-12)
        return best, bvec

    def run_field(segs, start, goal, steps=4000, step=0.02):
        P = np.array(start, float); tr = [P.copy()]
        for _ in range(steps):
            F = ka * (goal - P)
            for sgm in segs:
                d, n = segs_dist(P, [sgm])
                if d < rho0: F = F + kr * (1 / d - 1 / rho0) / d ** 2 * n
            if np.hypot(*F) < 1e-6: break
            P = P + step * F / np.hypot(*F); tr.append(P.copy())
            if np.hypot(*(goal - P)) < 0.05: break
        return np.array(tr)
    # case 1: two posts; case 2: U-shaped bay open towards the robot
    posts = [((5.0, 0.3), (5.0, 1.1)), ((7.5, -1.1), (7.5, -0.3))]
    cup = [((5.0, -1.5), (6.5, -1.5)), ((6.5, -1.5), (6.5, 1.5)), ((6.5, 1.5), (5.0, 1.5))]
    goal = np.array([10.0, 0.0])
    t1 = run_field(posts, (0.0, 0.0), goal); t2 = run_field(cup, (0.0, 0.0), goal)
    p("Two posts: final distance to goal", float(np.hypot(*(t1[-1] - goal))), "m"); p("  steps", len(t1) - 1)
    p("U-shaped bay: final distance to goal", float(np.hypot(*(t2[-1] - goal))), "m")
    p("  final x", float(t2[-1][0]), "m"); p("  final y", float(t2[-1][1]), "m"); p("  steps", len(t2) - 1)
    p("Two posts: min distance to a post along the way", min(segs_dist(q, posts)[0] for q in t1), "m")
    # oscillation in a corridor: lateral excursions
    out["pf"] = {"t1": t1[::5].tolist(), "t2": t2[::5].tolist(), "posts": posts, "cup": cup}
    jdump()

# ======================================================================== 13.8 smoothing and velocity profiles
VMAX, ALON, ALAT = 1.0, 0.5, 1.0


def fillet(P, R):
    """Replace each corner of polyline P by a circular arc of radius up to R; returns samples and curvature."""
    pts, kap = [P[0]], [0.0]
    cur = np.array(P[0], float)
    for i in range(1, len(P) - 1):
        a, b, c = np.array(P[i - 1]), np.array(P[i]), np.array(P[i + 1])
        u, v = (a - b) / np.hypot(*(a - b)), (c - b) / np.hypot(*(c - b))
        phi = math.acos(np.clip(np.dot(u, v), -1, 1))          # interior angle
        turn = math.pi - phi
        if turn < 1e-6:
            continue
        Lmax = 0.5 * min(np.hypot(*(a - b)), np.hypot(*(c - b)))
        r = min(R, Lmax * math.tan(phi / 2))
        t = r / math.tan(phi / 2)
        p1, p2 = b + u * t, b + v * t
        # straight part
        n = max(2, int(np.hypot(*(p1 - cur)) / 0.05))
        for s in np.linspace(0, 1, n)[1:]:
            pts.append(cur + (p1 - cur) * s); kap.append(0.0)
        # arc
        bis = (u + v) / np.hypot(*(u + v)); centre = b + bis * r / math.sin(phi / 2)
        a0 = math.atan2(*(p1 - centre)[::-1]); a1 = math.atan2(*(p2 - centre)[::-1])
        da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        m = max(2, int(abs(da) * r / 0.05))
        for s in np.linspace(0, 1, m)[1:]:
            ang = a0 + da * s; pts.append(centre + r * np.array([math.cos(ang), math.sin(ang)])); kap.append(1 / r)
        cur = p2
    n = max(2, int(np.hypot(*(np.array(P[-1]) - cur)) / 0.05))
    for s in np.linspace(0, 1, n)[1:]:
        pts.append(cur + (np.array(P[-1]) - cur) * s); kap.append(0.0)
    return np.array(pts), np.array(kap)


def vprofile(P, kap, v0=0.0, v1=0.0):
    ds = np.hypot(*np.diff(P, axis=0).T)
    vl = np.minimum(VMAX, np.sqrt(ALAT / np.maximum(kap, 1e-9)))
    v = vl.copy(); v[0] = v0; v[-1] = v1
    for i in range(1, len(v)):
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * ALON * ds[i - 1]))
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * ALON * ds[i]))
    vm = 0.5 * (v[1:] + v[:-1])
    T = float(np.sum(ds / np.maximum(vm, 1e-9)))
    return v, np.r_[0, np.cumsum(ds)], T


if PART in ("all", "smooth"):
    print("=== 13.8 smoothing and velocity profiles ===")
    # hand examples
    L = 20.0; t_acc = VMAX / ALON; d_acc = VMAX ** 2 / (2 * ALON)
    p("Trapezoid 20 m: acceleration time", t_acc, "s"); p("  acceleration distance", d_acc, "m")
    p("  total time", 2 * t_acc + (L - 2 * d_acc) / VMAX, "s")
    L2 = 0.8; vp = math.sqrt(ALON * L2)
    p("Triangle 0.8 m: peak speed", vp, "m/s"); p("  time", 2 * vp / ALON, "s")
    for R in (0.5, 1.0, 2.0):
        p(f"Corner speed limit, radius {R} m", min(VMAX, math.sqrt(ALAT * R)), "m/s")
    res = 0.05
    occ, rects = warehouse(res); clr = clearance(occ, res)
    free = clr > 0.30
    routes = {"dock-pack": (DOCK, PACK), "dock-pick": (DOCK, PICK)}
    sm = {}
    infl = np.where(clr <= 0.30, 1.0, np.where(clr <= 1.0, np.exp(-3 * (clr - 0.30)), 0.0))
    cs_m = CSpace(clr > 0.55, res)
    for name, (A, B) in routes.items():
        pth0, _, _, _, _ = grid_search(free, to_cell(A, res), to_cell(B, res), nbrs=N8, heur=octile)
        P0 = np.array([to_xy(cc, res) for cc in pth0]); P0[0], P0[-1] = A, B
        Q0 = shortcut(CSpace(free, res), P0)
        F0, k0 = fillet(Q0, 1.0)
        p(f"{name}: shortest grid path, shortcut and filleted: min clearance", float(min(clr[to_cell(q, res)] for q in F0)), "m")
        pth, c, e, t, _ = grid_search(free, to_cell(A, res), to_cell(B, res), nbrs=N8, heur=octile, cellcost=infl, alpha=2.0)
        P = np.array([to_xy(cc, res) for cc in pth]); P[0], P[-1] = A, B
        Q = shortcut(cs_m, P)
        p(f"{name}: cost-aware grid path length", path_length(pth, res), "m")
        p("  shortcut polyline vertices (clearance > 0.55 m)", len(Q)); p("  shortcut length", float(np.sum(np.hypot(*np.diff(Q, axis=0).T))), "m")
        F, kap = fillet(Q, 1.0)
        v, s, T = vprofile(F, kap)
        p("  filleted length", float(s[-1]), "m"); p("  min corner radius used", float(1 / kap.max()), "m")
        p("  min clearance of filleted path", float(min(clr[to_cell(q, res)] for q in F)), "m")
        p("  travel time (v 1.0, a 0.5, lateral 1.0)", T, "s"); p("  mean speed", s[-1] / T, "m/s")
        # cubic spline through the shortcut vertices
        from scipy.interpolate import CubicSpline
        ch = np.r_[0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
        spx, spy = CubicSpline(ch, Q[:, 0], bc_type="natural"), CubicSpline(ch, Q[:, 1], bc_type="natural")
        ss = np.linspace(0, ch[-1], int(ch[-1] / 0.05))
        X, Y = spx(ss), spy(ss); dX, dY = spx(ss, 1), spy(ss, 1); ddX, ddY = spx(ss, 2), spy(ss, 2)
        ks = np.abs(dX * ddY - dY * ddX) / np.maximum((dX ** 2 + dY ** 2) ** 1.5, 1e-9)
        Sp = np.c_[X, Y]
        cl_sp = [clr[to_cell(q, res)] if 0 <= q[0] < 60 and 0 <= q[1] < 20 else -1 for q in Sp]
        p("  spline: max curvature", float(ks.max()), "1/m"); p("  spline: min clearance", float(min(cl_sp)), "m")
        p("  spline: samples inside C-obstacles", int(np.sum(np.array(cl_sp) <= 0.30)))
        vs, ss2, Ts = vprofile(Sp, ks)
        p("  spline travel time", Ts, "s")
        sm[name] = {"grid0": P0[::4].tolist(), "short0": Q0.tolist(), "grid": P[::4].tolist(), "short": Q.tolist(), "fil": F[::2].tolist(), "v": v[::2].tolist(),
                    "s": s[::2].tolist(), "spline": Sp[::2].tolist(), "ks": ks[::2].tolist(), "kap": kap[::2].tolist(), "T": T}
    out["smooth"] = sm
    Tp = sm["dock-pack"]["T"]
    p("R9: round trip drive time dock-pack-dock", 2 * Tp, "s"); p("  time per trip at 16 trips/h", 3600 / 16, "s")
    p("  left for loading, unloading and waiting", 3600 / 16 - 2 * Tp, "s")
    jdump()

# ======================================================================== 13.9 Dubins, hybrid A*
if PART in ("all", "dubins"):
    print("=== 13.9 Dubins paths ===")
    for (q0, q1, r) in (((0, 0, 0), (0, 4, math.pi), 1.0), ((0, 0, 0), (4, 4, math.pi / 2), 1.0), ((0, 0, 0), (6, -2, -math.pi / 2), 1.5)):
        D = dubins(q0, q1, r)
        print(f"  q0 {q0}, q1 ({q1[0]}, {q1[1]}, {math.degrees(q1[2]):.0f} deg), r {r}")
        best = min(D, key=lambda k: D[k][0])
        for k, (L, seg) in sorted(D.items(), key=lambda kv: kv[1][0]):
            pts = dubins_sample(q0, k, seg, r, step=0.005)
            err = math.hypot(pts[-1, 0] - q1[0], pts[-1, 1] - q1[1]); eth = abs((pts[-1, 2] - q1[2] + math.pi) % (2 * math.pi) - math.pi)
            print(f"    {k}: length {L:.3f} m, end error {err * 1000:.1f} mm, {math.degrees(eth):.2f} deg")
        p("  shortest", D[best][0], "m"); print("    word", best)
    q0, q1, r = (0, 0, 0), (4, 4, math.pi / 2), 1.0
    D = dubins(q0, q1, r)
    out["dubins"] = {k: dubins_sample(q0, k, v[1], r)[:, :2].tolist() for k, v in D.items()}
    out["dubins_len"] = {k: v[0] for k, v in D.items()}
    jdump()

# ======================================================================== 13.9 hybrid A*
if PART in ("all", "hybrid"):
    print("=== 13.9 hybrid A* ===")
    import heapq
    res = 0.05; Wd, Hd = 12.0, 8.0
    occ = np.zeros((int(Hd / res), int(Wd / res)), bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    def block(x0, y0, x1, y1): occ[int(y0 / res):int(y1 / res), int(x0 / res):int(x1 / res)] = True
    block(0, 6.0, 7.4, 8.0); block(8.6, 6.0, 12.0, 8.0)       # bay 1.2 m wide, 2.0 m deep
    block(4.0, 3.0, 5.0, 4.0)                                  # a pallet
    Lr, Wr, Rmin = 0.90, 0.60, 1.5
    body = np.array([[x, y] for x in np.linspace(-Lr / 2, Lr / 2, 10) for y in np.linspace(-Wr / 2, Wr / 2, 7)
                     if abs(x) > Lr / 2 - 1e-9 or abs(y) > Wr / 2 - 1e-9])

    def collide(x, y, th):
        c, s = math.cos(th), math.sin(th)
        P = body @ np.array([[c, s], [-s, c]]) + [x, y]
        ci = (P[:, 0] / res).astype(int); ri = (P[:, 1] / res).astype(int)
        if (ci < 0).any() or (ri < 0).any() or (ci >= occ.shape[1]).any() or (ri >= occ.shape[0]).any(): return True
        return bool(occ[ri, ci].any())

    start, goal = (2.0, 2.0, 0.0), (8.0, 6.9, -math.pi / 2)
    # 2D holonomic heuristic with obstacles: Dijkstra from goal on cells with clearance > 0.30 m
    clr_h = ndimage.distance_transform_edt(~occ) * res - res / 2
    fr = clr_h > 0.30
    gcell = to_cell(goal, res)
    dist2 = np.full(occ.shape, np.inf); dist2[gcell] = 0; pq = [(0.0, gcell)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist2[u]: continue
        for dr, dc, l in N8:
            v = (u[0] + dr, u[1] + dc)
            if 0 <= v[0] < occ.shape[0] and 0 <= v[1] < occ.shape[1] and fr[v] and d + l * res < dist2[v]:
                dist2[v] = d + l * res; heapq.heappush(pq, (d + l * res, v))

    def heur(x, y):
        h2 = dist2[to_cell((x, y), res)]
        return max(math.hypot(goal[0] - x, goal[1] - y), h2 if np.isfinite(h2) else 0.0)

    STEP = 0.5; ks = (-1 / Rmin, 0.0, 1 / Rmin)
    def key(x, y, th): return (int(x / 0.25), int(y / 0.25), int(round(th / (5 * deg))) % 72)
    t0 = time.perf_counter()
    pq = [(heur(*start[:2]), 0.0, start, None, 1)]; seen = {}; parent = {}; exp = 0; goal_node = None
    while pq:
        f, g, q, pk, dirn = heapq.heappop(pq)
        k = key(*q)
        if k in seen: continue
        seen[k] = q; parent[k] = (pk, q, dirn); exp += 1
        if math.hypot(q[0] - goal[0], q[1] - goal[1]) < 3.0:
            shot = None
            for rev in (False, True):
                q0 = (q[0], q[1], q[2] + (math.pi if rev else 0)); q1 = (goal[0], goal[1], goal[2] + (math.pi if rev else 0))
                Dd = dubins(q0, q1, Rmin); wb = min(Dd, key=lambda w: Dd[w][0])
                if Dd[wb][0] > math.hypot(q[0] - goal[0], q[1] - goal[1]) + 2.0:
                    continue                             # reject loops: accept only short, direct shots
                pts = dubins_sample(q0, wb, Dd[wb][1], Rmin, step=0.05)
                if not any(collide(a, b, c - (math.pi if rev else 0)) for a, b, c in pts):
                    shot = (pts, rev, Dd[wb][0]); break
            if shot is not None:
                goal_node = k; analytic = shot; break
        for d in (1, -1):
            for kap in ks:
                x, y, th = q; okm = True
                for _ in range(5):                       # 5 sub-steps of 0.1 m
                    ds = d * STEP / 5
                    x += ds * math.cos(th + kap * ds / 2); y += ds * math.sin(th + kap * ds / 2); th += kap * ds
                    if collide(x, y, th): okm = False; break
                if not okm: continue
                cost = STEP * (1.0 if d > 0 else 2.0) + (1.0 if d != dirn else 0.0) + (0.05 if kap else 0.0)
                nk = key(x, y, th)
                if nk not in seen:
                    heapq.heappush(pq, (g + cost + heur(x, y), g + cost, (x, y, th), k, d))
    tH = time.perf_counter() - t0
    seq = []
    k = goal_node
    while k is not None:
        pk, q, d = parent[k]; seq.append((q, d)); k = pk
    seq = seq[::-1]
    nprim = len(seq) - 1
    rev_prim = STEP * sum(1 for q_, d_ in seq[1:] if d_ < 0)
    pts, rev, Ls = analytic
    dlast = -1 if rev else 1
    seq += [((a, b, c - (math.pi if rev else 0)), dlast) for a, b, c in pts[1::10]] + [((goal[0], goal[1], goal[2]), dlast)]
    nsw = sum(1 for a, b in zip(seq[1:-1], seq[2:]) if a[1] != b[1])
    lenp = STEP * nprim + Ls
    qf = (pts[-1][0], pts[-1][1], pts[-1][2] - (math.pi if rev else 0))
    p("  primitive steps of 0.5 m", nprim); p("  reverse length", rev_prim + (Ls if rev else 0), "m")
    p("  analytic Dubins expansion: reverse", int(rev)); p("  analytic segment length", Ls, "m")
    p("Hybrid A*: expansions", exp); p("  time", tH, "s"); p("  path length", lenp, "m")
    p("  direction changes", nsw)
    p("  final position error", math.hypot(qf[0] - goal[0], qf[1] - goal[1]) * 1000, "mm")
    p("  final heading error", math.degrees((qf[2] - goal[2] + math.pi) % (2 * math.pi) - math.pi), "deg")
    out["hybrid"] = {"path": [list(q) + [d] for q, d in seq], "analytic": pts[:, :2].tolist(), "occ_rects": [[0, 6.0, 7.4, 8.0], [8.6, 6.0, 12.0, 8.0], [4.0, 3.0, 5.0, 4.0]],
                     "start": start, "goal": goal}
    jdump()

# ======================================================================== 13.10 coverage
def lanes(cells, orient, spacing=0.45, margin=0.25):
    path = []
    for (x0, y0, x1, y1) in cells:
        if orient == "v":
            xs = np.linspace(x0 + margin, x1 - margin, int(math.ceil((x1 - x0 - 2 * margin) / spacing)) + 1)
            for i, x in enumerate(xs):
                a, b = (y0 + margin, y1 - margin) if i % 2 == 0 else (y1 - margin, y0 + margin)
                path += [(x, a), (x, b)]
        else:
            ys = np.linspace(y0 + margin, y1 - margin, int(math.ceil((y1 - y0 - 2 * margin) / spacing)) + 1)
            for i, y in enumerate(ys):
                a, b = (x0 + margin, x1 - margin) if i % 2 == 0 else (x1 - margin, x0 + margin)
                path += [(a, y), (b, y)]
    return np.array(path)


if PART in ("all", "coverage"):
    print("=== 13.10 coverage ===")
    Wc, Hc, ob = 20.0, 12.0, (8, 4, 12, 8)
    res = 0.05
    occ = np.zeros((int(Hc / res), int(Wc / res)), bool)
    occ[int(ob[1] / res):int(ob[3] / res), int(ob[0] / res):int(ob[2] / res)] = True
    freeA = (~occ).sum() * res * res
    cv = {}
    for orient, cells in (("v", [(0, 0, 8, 12), (8, 0, 12, 4), (12, 0, 20, 12), (8, 8, 12, 12)]),
                          ("h", [(0, 0, 20, 4), (0, 4, 8, 8), (0, 8, 20, 12), (12, 4, 20, 8)])):
        occw = occ.copy(); occw[0, :] = occw[-1, :] = occw[:, 0] = occw[:, -1] = True
        fr_c = (ndimage.distance_transform_edt(~occw) * res - res / 2) > 0.15
        csc = CSpace(fr_c, res)

        def transit(a, b):
            if csc.seg_ok(np.array(a), np.array(b)):
                return [tuple(b)], float(np.hypot(b[0] - a[0], b[1] - a[1]))
            pth, c, _, _, _ = grid_search(fr_c, to_cell(a, res), to_cell(b, res), nbrs=N8, heur=octile)
            if not pth:
                print("transit failed", a, b, fr_c[to_cell(a, res)], fr_c[to_cell(b, res)]); raise SystemExit
            Pt = shortcut(csc, np.array([to_xy(q, res) for q in pth]))
            return [tuple(x) for x in Pt[1:-1]] + [tuple(b)], c * res

        def cell_lanes(cell, flip_order, flip_dir):
            Q = lanes([cell], orient)
            nl_ = len(Q) // 2
            L_ = [Q[2 * i:2 * i + 2] for i in range(nl_)]
            if flip_order: L_ = L_[::-1]
            out_ = []
            for i, seg in enumerate(L_):
                seg = seg if tuple(seg[0]) < tuple(seg[1]) else seg[::-1]      # ascending first
                seg = seg if ((i % 2 == 0) ^ flip_dir) else seg[::-1]
                out_ += [tuple(seg[0]), tuple(seg[1])]
            # make consecutive lanes alternate properly
            return out_
        remaining = list(cells); cur = None; P = []; nl = 0; ntransit = 0
        while remaining:
            best = None
            for cell in remaining:
                for fo in (False, True):
                    for fd in (False, True):
                        Ls_ = cell_lanes(cell, fo, fd)
                        d = 0.0 if cur is None else float(np.hypot(Ls_[0][0] - cur[0], Ls_[0][1] - cur[1]))
                        if best is None or d < best[0]: best = (d, cell, Ls_)
            _, cell, Ls_ = best
            if cur is not None:
                seg, _ = transit(cur, Ls_[0]); P += seg[:-1]
                if len(seg) > 1: ntransit += 1
            P += Ls_; cur = Ls_[-1]; nl += len(Ls_) // 2; remaining.remove(cell)
        P = np.array(P); turns = nl - 1
        L = float(np.sum(np.hypot(*np.diff(P, axis=0).T)))
        # coverage: rasterise a 0.5 m swath
        cov = np.zeros_like(occ)
        yy, xx = np.mgrid[0:occ.shape[0], 0:occ.shape[1]]; X = (xx + 0.5) * res; Y = (yy + 0.5) * res
        for a, b in zip(P[:-1], P[1:]):
            ab = b - a; l2 = max(np.dot(ab, ab), 1e-12)
            t = np.clip(((X - a[0]) * ab[0] + (Y - a[1]) * ab[1]) / l2, 0, 1)
            d = np.hypot(X - (a[0] + t * ab[0]), Y - (a[1] + t * ab[1]))
            cov |= d <= 0.25
        pct = 100 * (cov & ~occ).sum() / (~occ).sum()
        # check transitions do not cross the obstacle
        cross = 0
        for a, b in zip(P[:-1], P[1:]):
            for s in np.linspace(0, 1, 50):
                q = a + s * (b - a)
                if occ[min(int(q[1] / res), occ.shape[0] - 1), min(int(q[0] / res), occ.shape[1] - 1)]: cross += 1; break
        T = L / 0.5 + 4.0 * turns
        name = "lanes along y (vertical)" if orient == "v" else "lanes along x (horizontal)"
        p(f"{name}: lanes", nl); p("  path length", L, "m"); p("  coverage of free area", pct, "%")
        p("  transitions re-routed round the obstacle", ntransit); p("  segments crossing the obstacle after re-routing", cross); p("  time at 0.5 m/s + 4 s per turn", T / 60, "min")
        cv[orient] = {"P": P.tolist(), "pct": pct, "L": L, "turns": turns}
    p("Free floor area", freeA, "m2")
    out["coverage"] = cv
    # farm field hand example
    nf = math.ceil(50 / 3); p("Field 100 x 50 m, 3 m implement: passes", nf); p("  straight length", nf * 100 + (nf - 1) * 3, "m")
    jdump()

# ======================================================================== RRT* radius constant and narrow-aisle sampling
if PART in ("all", "gamma"):
    print("=== RRT* constant ===")
    mu = 699.2; d = 2
    p("gamma lower bound (2(1+1/d))^(1/d) (mu/zeta_d)^(1/d)", (2 * (1 + 1 / d)) ** (1 / d) * (mu / math.pi) ** (1 / d), "m")
    p("RRT* radius at n = 20000, gamma 40", min(40 * math.sqrt(math.log(20000) / 20000), 2.0), "m")
    frac = 0.6 * 40 / mu
    p("Fraction of free C-space in aisle 4 band (0.6 m x 40 m)", frac)
    for n in (500, 1000, 2000):
        p(f"  expected PRM samples in aisle 4, n = {n}", n * frac)
