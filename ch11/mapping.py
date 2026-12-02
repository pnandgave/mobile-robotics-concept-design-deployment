"""Chapter 11 calculations: log-odds occupancy updates, Bresenham ray tracing, occupancy grid
mapping with known poses, costmap inflation, map storage and resolution effects.
Python 3 standard library only; fixed random seed. Every number quoted in Chapter 11 is printed here.
"""
import math, json, os, random, heapq
def p(label, value, unit="", fmt="{:.4g}"):
    print(f"{label:<70s} {fmt.format(value):>12s} {unit}")
out = {}
L = lambda pr: math.log(pr / (1 - pr))
P = lambda l: 1 - 1 / (1 + math.exp(l))

print("=== 11.2 log-odds ===")
p_hit, p_miss = 0.7, 0.4
l_hit, l_miss = L(p_hit), L(p_miss)
p("l_occ for p = 0.7", l_hit); p("l_free for p = 0.4", l_miss)
l = 0.0; seq = []
for z in ("hit", "hit", "hit"):
    l += l_hit if z == "hit" else l_miss
    seq.append(P(l))
p("After 3 hits: p", seq[-1])
l = l_hit + 2 * l_miss
p("After 1 hit, 2 misses: p", P(l))
l = 2 * l_hit + l_miss
p("After 2 hits, 1 miss: p", P(l))
# clamping
lmax, lmin = L(0.97), L(0.12)
p("Clamp upper log-odds (p 0.97)", lmax); p("Clamp lower log-odds (p 0.12)", lmin)
n_miss_clamped = math.ceil(lmax / -l_miss)
p("Misses to bring clamped occupied cell below 0.5", n_miss_clamped)
l50 = 50 * l_hit
p("Misses needed after 50 hits without clamping", math.ceil(l50 / -l_miss))
p("Time at 10 Hz scan rate, clamped", n_miss_clamped / 10, "s")
p("Time at 10 Hz scan rate, unclamped", math.ceil(l50 / -l_miss) / 10, "s")
curve = []
l = 0.0; lc = 0.0
for k in range(80):
    z = "hit" if k < 50 else "miss"
    d = l_hit if z == "hit" else l_miss
    l += d; lc = min(lmax, max(lmin, lc + d))
    curve.append((k + 1, P(l), P(lc)))
out["logodds"] = curve

print("=== 11.2 Bresenham ===")
def bresenham(x0, y0, x1, y1):
    cells = []; dx = abs(x1 - x0); dy = -abs(y1 - y0); sx = 1 if x0 < x1 else -1; sy = 1 if y0 < y1 else -1; err = dx + dy
    while True:
        cells.append((x0, y0))
        if x0 == x1 and y0 == y1: break
        e2 = 2 * err
        if e2 >= dy: err += dy; x0 += sx
        if e2 <= dx: err += dx; y0 += sy
    return cells
c = bresenham(0, 0, 7, 3)
print("  cells from (0,0) to (7,3):", c)
out["bres"] = c

print("=== 11.7 occupancy grid with known poses ===")
random.seed(11)
res = 0.05
W_m, H_m = 30.0, 12.0
nx, ny = int((W_m + 0.1) / res), int((H_m + 0.1) / res)   # one extra row and column so the far walls fall inside
# ground-truth geometry: outer walls, two rack rows (solid back with legs), a pillar, a pallet
segs = [((0, 0), (30, 0)), ((30, 0), (30, 12)), ((30, 12), (0, 12)), ((0, 12), (0, 0)),
        ((3, 3.5), (27, 3.5)), ((3, 4.6), (27, 4.6)), ((3, 3.5), (3, 4.6)), ((27, 3.5), (27, 4.6)),     # rack row 1
        ((3, 7.4), (27, 7.4)), ((3, 8.5), (27, 8.5)), ((3, 7.4), (3, 8.5)), ((27, 7.4), (27, 8.5)),     # rack row 2
        ((14.6, 10.0), (15.4, 10.0)), ((15.4, 10.0), (15.4, 10.8)), ((15.4, 10.8), (14.6, 10.8)), ((14.6, 10.8), (14.6, 10.0)),  # pillar
        ((10.0, 5.6), (11.2, 5.6)), ((11.2, 5.6), (11.2, 6.4)), ((11.2, 6.4), (10.0, 6.4)), ((10.0, 6.4), (10.0, 5.6))]  # pallet in aisle
def raycast(x, y, a, maxd=10.0):
    best = maxd; dx, dy = math.cos(a), math.sin(a)
    for (x1, y1), (x2, y2) in segs:
        ex, ey = x2 - x1, y2 - y1; den = dx * ey - dy * ex
        if abs(den) < 1e-12: continue
        t = ((x1 - x) * ey - (y1 - y) * ex) / den; u = ((x1 - x) * dy - (y1 - y) * dx) / den
        if t > 0 and 0 <= u <= 1 and t < best: best = t
    return best
# truth raster
def seg_cells(s):
    (x1, y1), (x2, y2) = s
    return bresenham(int(x1 / res), int(y1 / res), int(min(x2, W_m - 1e-6) / res), int(min(y2, H_m - 1e-6) / res))
truth = set()
for s in segs:
    for cxy in seg_cells(s): truth.add(cxy)
grid = [[0.0] * ny for _ in range(nx)]
# path: down the middle aisle and back along the outer aisles
poses = []
for x in [i * 0.5 for i in range(2, 57)]: poses.append((x, 6.0 if not (9.3 < x < 11.9) else 5.1, 0.0))
for x in [i * 0.5 for i in range(56, 1, -1)]: poses.append((x, 1.75, math.pi))
for x in [i * 0.5 for i in range(2, 57)]: poses.append((x, 10.25 if not (13.5 < x < 16.5) else 9.3, 0.0))
fov = 275 * math.pi / 180; nb = 276
sig = 0.02
updates = 0
for (px, py, pth) in poses:
    for b in range(nb):
        a = pth - fov / 2 + b * fov / (nb - 1)
        rng = raycast(px, py, a) 
        hit = rng < 10.0
        z = rng + random.gauss(0, sig) if hit else 10.0
        ex, ey = px + z * math.cos(a), py + z * math.sin(a)
        i0, j0 = int(px / res), int(py / res); i1, j1 = int(ex / res), int(ey / res)
        cells = bresenham(i0, j0, i1, j1)
        for (i, j) in cells[:-1]:
            if 0 <= i < nx and 0 <= j < ny:
                grid[i][j] = max(lmin, grid[i][j] + l_miss); updates += 1
        if hit:
            i, j = cells[-1]
            if 0 <= i < nx and 0 <= j < ny:
                grid[i][j] = min(lmax, grid[i][j] + l_hit); updates += 1
p("Poses", len(poses)); p("Beams per scan", nb); p("Cell updates", updates)
n_occ = n_free = n_unk = 0; tp = fp = 0
for i in range(nx):
    for j in range(ny):
        pr = P(grid[i][j])
        if grid[i][j] == 0.0: n_unk += 1
        elif pr > 0.65:
            n_occ += 1
            near = any((i + di, j + dj) in truth for di in (-1, 0, 1) for dj in (-1, 0, 1))
            tp += near; fp += (not near)
        elif pr < 0.25: n_free += 1
tot = nx * ny
p("Grid cells", tot); p("Occupied cells (p > 0.65)", n_occ); p("Free cells (p < 0.25)", n_free); p("Unknown cells", n_unk)
p("Occupied cells within one cell of true surface", 100 * tp / max(1, n_occ), "%")

# same mapping with drifting (dead-reckoned) poses: heading error grows 0.01 deg per metre travelled
random.seed(12)
drift_grid = [[0.0] * ny for _ in range(nx)]
travelled = 0.0; ex_ = ey_ = 0.0; eth = 0.0; prev = poses[0]
for (px, py, pth) in poses:
    dd = math.hypot(px - prev[0], py - prev[1]); travelled += dd
    eth = 0.01 * math.pi / 180 * travelled
    ex_ += dd * math.cos(pth + eth) - dd * math.cos(pth); ey_ += dd * math.sin(pth + eth) - dd * math.sin(pth)
    prev = (px, py, pth)
    bx, by, bth = px + ex_, py + ey_, pth + eth      # believed pose
    for b in range(nb):
        a_true = pth - fov / 2 + b * fov / (nb - 1)
        rng = raycast(px, py, a_true); hit = rng < 10.0
        z = rng + random.gauss(0, sig) if hit else 10.0
        a_b = a_true - pth + bth
        ex2, ey2 = bx + z * math.cos(a_b), by + z * math.sin(a_b)
        cells = bresenham(int(bx / res), int(by / res), int(ex2 / res), int(ey2 / res))
        for (i, j) in cells[:-1]:
            if 0 <= i < nx and 0 <= j < ny: drift_grid[i][j] = max(lmin, drift_grid[i][j] + l_miss)
        if hit:
            i, j = cells[-1]
            if 0 <= i < nx and 0 <= j < ny: drift_grid[i][j] = min(lmax, drift_grid[i][j] + l_hit)
p("Drift run: total path length", travelled, "m")
p("Drift run: final heading error", eth * 180 / math.pi, "deg"); p("Drift run: final position error", math.hypot(ex_, ey_), "m")
n2 = tp2 = 0
for i in range(nx):
    for j in range(ny):
        if drift_grid[i][j] != 0 and P(drift_grid[i][j]) > 0.65:
            n2 += 1; tp2 += any((i + di, j + dj) in truth for di in (-1, 0, 1) for dj in (-1, 0, 1))
p("Drift run: occupied cells", n2); p("Drift run: within one cell of true surface", 100 * tp2 / max(1, n2), "%")
out["drift_grid"] = [[round(P(drift_grid[i][j]), 2) if drift_grid[i][j] != 0 else -1 for j in range(0, ny, 2)] for i in range(0, nx, 2)]
out["grid"] = [[round(P(grid[i][j]), 2) if grid[i][j] != 0 else -1 for j in range(0, ny, 2)] for i in range(0, nx, 2)]
out["poses"] = poses[::4]; out["segs"] = segs

print("=== 11.6 costmap inflation ===")
Lr, Wr = 0.90, 0.60
r_ins = Wr / 2; r_circ = math.hypot(Lr / 2, Wr / 2)
p("Inscribed radius", r_ins, "m"); p("Circumscribed radius", r_circ, "m")
def cost(d, k, rins=r_ins):
    if d <= 0: return 254
    if d <= rins: return 253
    return int(252 * math.exp(-k * (d - rins)))
for k in (1.0, 3.0, 10.0):
    for d in (0.4, 0.5, 0.6, 0.8):
        p(f"Cost at {d} m, scaling {k}", cost(d, k))
# aisle 1.2 m centred
p("Cost at centre of 1.2 m aisle (d = 0.6), k = 3", cost(0.6, 3.0))
p("Width of band where centre is not inscribed-lethal in 1.2 m aisle", 1.2 - 2 * r_ins, "m")
p("Spot turn in 1.2 m aisle: clearance margin d - r_circ at centre", 0.6 - r_circ, "m")
out["costcurve"] = {str(k): [(d / 100, cost(d / 100, k)) for d in range(0, 121)] for k in (1.0, 3.0, 10.0)}
# inflated costmap of the built grid (coarse 0.1 m for figure)
occ = [(i, j) for i in range(0, nx, 2) for j in range(0, ny, 2) if grid[i][j] != 0 and P(grid[i][j]) > 0.65]
infl_r = 1.0; k_use = 3.0
cnx, cny = nx // 2, ny // 2
cm = [[0] * cny for _ in range(cnx)]
rc = int(infl_r / (2 * res))
for (i, j) in occ:
    ci, cj = i // 2, j // 2
    for di in range(-rc, rc + 1):
        for dj in range(-rc, rc + 1):
            a, b = ci + di, cj + dj
            if 0 <= a < cnx and 0 <= b < cny:
                d = math.hypot(di, dj) * 2 * res
                if d <= infl_r:
                    cm[a][b] = max(cm[a][b], cost(d, k_use))
out["costmap"] = cm

print("=== 11.8 storage and resolution ===")
for r_ in (0.10, 0.05, 0.025):
    n = int(60 / r_) * int(20 / r_)
    p(f"2D grid 60 x 20 m at {r_} m: cells", n); p("  bytes at 1 byte/cell", n / 1e6, "MB")
n3 = int(60 / 0.05) * int(20 / 0.05) * int(5 / 0.05)
p("3D voxel grid 60 x 20 x 5 m at 0.05 m: voxels", n3)
p("  at 4 bytes (float log-odds)", n3 * 4 / 1e6, "MB")
p("Octree depth for 60 m at 0.05 m leaves", math.ceil(math.log2(60 / 0.05)))
p("Max quantisation error, half cell diagonal at 0.05 m", 0.05 / math.sqrt(2) * 1000, "mm")
# narrow gap: 0.80 m true gap, robot width 0.60; grid rounding to whole cells
for r_ in (0.05, 0.10, 0.20):
    worst = 0.80 - 2 * r_    # each side may grow by up to one cell
    p(f"Worst-case mapped gap for 0.80 m true gap at {r_} m cells", worst, "m")
# feature map vs grid; EKF landmark covariance size
for n_lm in (12, 100, 1000):
    p(f"EKF-SLAM covariance entries for {n_lm} landmarks", (2 * n_lm + 3) ** 2)

print("=== 11.4 topological map ===")
nodes = {"Dock": (2, 6), "A1": (5, 6), "A2": (15, 6), "A3": (25, 6), "B1": (5, 1.75), "B3": (25, 1.75),
         "C1": (5, 10.25), "C3": (25, 10.25), "Pack": (28.5, 6)}
edges = [("Dock", "A1"), ("A1", "A2"), ("A2", "A3"), ("A3", "Pack"), ("A1", "B1"), ("B1", "B3"), ("B3", "A3"),
         ("A1", "C1"), ("C1", "C3"), ("C3", "A3")]
adj = {n: [] for n in nodes}
for a_, b_ in edges:
    d = math.dist(nodes[a_], nodes[b_]); adj[a_].append((b_, d)); adj[b_].append((a_, d))
def dijkstra(s, t, blocked=()):
    dist = {s: 0.0}; prev = {}; pq = [(0.0, s)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == t: break
        for v, w in adj[u]:
            if (u, v) in blocked or (v, u) in blocked: continue
            nd = d + w
            if nd < dist.get(v, 1e9): dist[v] = nd; prev[v] = u; heapq.heappush(pq, (nd, v))
    path = [t]
    while path[-1] != s: path.append(prev[path[-1]])
    return dist[t], path[::-1]
d1, p1 = dijkstra("Dock", "Pack")
d2, p2 = dijkstra("Dock", "Pack", blocked=[("A1", "A2")])
p("Dock to Pack shortest", d1, "m"); print("   path", p1)
p("With A1-A2 blocked (pallet)", d2, "m"); print("   path", p2)
p("Nodes", len(nodes)); p("Edges", len(edges))
out["topo"] = dict(nodes=nodes, edges=edges, p1=p1, p2=p2)
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_out"), exist_ok=True)
json.dump(out, open(os.path.join(os.path.dirname(__file__), "_out", "ch11.json"), "w"))
