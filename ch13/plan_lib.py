"""Library for Chapter 13: warehouse map, grid search (BFS, Dijkstra, A*, weighted A*, D* Lite),
line-of-sight, sampling-based planners (PRM, RRT, RRT*), Dubins paths, hybrid A*.
Python 3 with NumPy and SciPy (BSD licences). Author's own implementations."""
import math, heapq, time
import numpy as np
from scipy import ndimage

SQ2 = math.sqrt(2.0)
deg = math.pi / 180


# ============================================================ warehouse
def warehouse(res=0.05):
    """60 m x 20 m warehouse of the running example. Returns occupancy (row = y, col = x) and rack list."""
    nx, ny = int(round(60 / res)), int(round(20 / res))
    occ = np.zeros((ny, nx), bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    rects = [(10, 0, 50, 1.2),                                  # row A against south wall
             (10, 4.2, 29, 6.6), (31, 4.2, 50, 6.6),            # row B (double), cross-aisle at x 29-31
             (10, 9.6, 29, 12.0), (31, 9.6, 50, 12.0),          # row C (double)
             (10, 15.0, 29, 16.2), (31, 15.0, 50, 16.2),        # row D (single)
             (10, 17.4, 50, 18.6),                              # row E (single); 1.2 m aisle D-E
             (6.0, 6.0, 6.4, 6.4), (6.0, 14.0, 6.4, 14.4),      # pillars in the dock area
             (53, 3, 55, 6), (53, 14, 55, 17)]                  # packing stations
    for (x0, y0, x1, y1) in rects:
        occ[int(round(y0 / res)):int(round(y1 / res)), int(round(x0 / res)):int(round(x1 / res))] = True
    return occ, rects


def clearance(occ, res):
    """Distance (m) from each cell centre to the nearest occupied cell, measured to the cell's edge
    (centre-to-centre distance minus half a cell)."""
    return ndimage.distance_transform_edt(~occ) * res - res / 2


def to_cell(p, res):
    return (int(p[1] / res), int(p[0] / res))          # (row, col)


def to_xy(c, res):
    return ((c[1] + 0.5) * res, (c[0] + 0.5) * res)


# ============================================================ grid search
N4 = [(0, 1, 1.0), (1, 0, 1.0), (0, -1, 1.0), (-1, 0, 1.0)]
N8 = N4 + [(1, 1, SQ2), (1, -1, SQ2), (-1, 1, SQ2), (-1, -1, SQ2)]


def octile(a, b):
    dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    return max(dr, dc) + (SQ2 - 1) * min(dr, dc)


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def grid_search(free, start, goal, nbrs=N8, heur=None, w=1.0, cellcost=None, alpha=0.0, tie="h", corner_rule=True):
    """Best-first grid search. heur=None gives Dijkstra (uniform cost). w>1 gives weighted A*.
    cellcost: optional array in [0, 1] added as a penalty alpha*cellcost per unit length.
    Returns path (list of cells), cost, expansions, time."""
    t0 = time.perf_counter()
    ny, nx = free.shape
    g = np.full(free.shape, np.inf); g[start] = 0.0
    parent = {}
    closed = np.zeros(free.shape, bool)
    h0 = heur(start, goal) if heur else 0.0
    pq = [(w * h0, 0.0, 0.0, start)]
    exp = 0
    while pq:
        f, tb, gc, u = heapq.heappop(pq)
        if closed[u]:
            continue
        closed[u] = True; exp += 1
        if u == goal:
            break
        r, c = u
        for dr, dc, l in nbrs:
            v = (r + dr, c + dc)
            if not (0 <= v[0] < ny and 0 <= v[1] < nx) or not free[v] or closed[v]:
                continue
            if corner_rule and dr and dc and not (free[r + dr, c] and free[r, c + dc]):
                continue                                 # no corner cutting
            step = l * (1.0 + alpha * cellcost[v]) if cellcost is not None else l
            ng = gc + step
            if ng < g[v]:
                g[v] = ng; parent[v] = u
                hv = heur(v, goal) if heur else 0.0
                # tie-break on equal f: smaller h first (tie="h") or smaller g first (tie="g")
                heapq.heappush(pq, (ng + w * hv, hv if tie == "h" else ng, ng, v))
    path = []
    if closed[goal]:
        u = goal
        while u != start:
            path.append(u); u = parent[u]
        path.append(start); path.reverse()
    return path, g[goal], exp, time.perf_counter() - t0, closed


def bfs(free, start, goal, nbrs=N4):
    t0 = time.perf_counter()
    from collections import deque
    ny, nx = free.shape
    seen = np.zeros(free.shape, bool); seen[start] = True
    parent = {}; q = deque([start]); exp = 0
    while q:
        u = q.popleft(); exp += 1
        if u == goal:
            break
        for dr, dc, _ in nbrs:
            v = (u[0] + dr, u[1] + dc)
            if 0 <= v[0] < ny and 0 <= v[1] < nx and free[v] and not seen[v]:
                seen[v] = True; parent[v] = u; q.append(v)
    path = []
    if seen[goal]:
        u = goal
        while u != start:
            path.append(u); u = parent[u]
        path.append(start); path.reverse()
    return path, exp, time.perf_counter() - t0, seen


def path_length(path, res):
    P = np.array([to_xy(c, res) for c in path])
    return float(np.sum(np.hypot(*np.diff(P, axis=0).T)))


# ============================================================ D* Lite (Koenig & Likhachev), 8-connected grid
class DStarLite:
    def __init__(self, free, start, goal):
        self.free = free.copy(); self.ny, self.nx = free.shape
        self.s_start, self.goal = start, goal
        self.g = {}; self.rhs = {}; self.km = 0.0
        self.U = []; self.inU = {}
        self.exp = 0; self.reinserts = 0
        self.rhs[goal] = 0.0
        self._push(goal)

    def G(self, s): return self.g.get(s, math.inf)
    def R(self, s): return self.rhs.get(s, math.inf)
    def h(self, a, b): return octile(a, b)

    def key(self, s):
        m = min(self.G(s), self.R(s))
        return (m + self.h(self.s_start, s) + self.km, m)

    def _push(self, s):
        k = self.key(s); self.inU[s] = k; heapq.heappush(self.U, (k, s))

    def _top(self):
        while self.U:
            k, s = self.U[0]
            if self.inU.get(s) == k:
                return k, s
            heapq.heappop(self.U)
        return (math.inf, math.inf), None

    def nbrs(self, s):
        r, c = s
        for dr, dc, l in N8:
            v = (r + dr, c + dc)
            if 0 <= v[0] < self.ny and 0 <= v[1] < self.nx:
                yield v, l

    def cost(self, a, b, l):
        if not self.free[a] or not self.free[b]:
            return math.inf
        dr, dc = b[0] - a[0], b[1] - a[1]
        if dr and dc and not (self.free[a[0] + dr, a[1]] and self.free[a[0], a[1] + dc]):
            return math.inf
        return l

    def update_vertex(self, u):
        if u != self.goal:
            self.rhs[u] = min((self.cost(u, v, l) + self.G(v) for v, l in self.nbrs(u)), default=math.inf)
        if u in self.inU:
            del self.inU[u]
        if self.G(u) != self.R(u):
            self._push(u)

    def compute(self):
        while True:
            k_old, u = self._top()
            if u is None:
                break
            if not (k_old < self.key(self.s_start) or self.R(self.s_start) != self.G(self.s_start)):
                break
            heapq.heappop(self.U); del self.inU[u]
            k_new = self.key(u)
            if k_old < k_new:
                self._push(u); self.reinserts += 1       # key update only, not an expansion
            elif self.G(u) > self.R(u):
                self.exp += 1
                self.g[u] = self.R(u)
                for v, _ in self.nbrs(u):
                    self.update_vertex(v)
            else:
                self.exp += 1
                self.g[u] = math.inf
                self.update_vertex(u)
                for v, _ in self.nbrs(u):
                    self.update_vertex(v)

    def extract_path(self, maxlen=100000):
        s = self.s_start; path = [s]
        if self.G(s) == math.inf:
            return []
        while s != self.goal and len(path) < maxlen:
            best, bv = math.inf, None
            for v, l in self.nbrs(s):
                c = self.cost(s, v, l) + self.G(v)
                if c < best:
                    best, bv = c, v
            s = bv; path.append(s)
        return path

    def move_to(self, s_new, s_last):
        self.km += self.h(s_last, s_new); self.s_start = s_new

    def block(self, cells):
        changed = set()
        for c in cells:
            if self.free[c]:
                self.free[c] = False; changed.add(c)
        for c in changed:
            self.update_vertex(c)
            for v, _ in self.nbrs(c):
                self.update_vertex(v)


# ============================================================ continuous helpers
class CSpace:
    """Point-robot C-space from a boolean free grid; segment checks by sampling."""
    def __init__(self, free, res):
        self.free, self.res = free, res
        self.ny, self.nx = free.shape

    def ok(self, P):
        P = np.atleast_2d(P)
        c = (P[:, 0] / self.res).astype(int); r = (P[:, 1] / self.res).astype(int)
        inside = (c >= 0) & (c < self.nx) & (r >= 0) & (r < self.ny)
        out = np.zeros(len(P), bool)
        out[inside] = self.free[r[inside], c[inside]]
        return out

    def seg_ok(self, a, b, step=0.025):
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / step) + 1)
        t = np.linspace(0, 1, n)[:, None]
        return bool(np.all(self.ok(a + t * (b - a))))

    def seg_ok_many(self, a, B, step=0.025):
        """Vectorised check of segments from point a to each row of B."""
        if len(B) == 0:
            return np.zeros(0, bool)
        L = np.hypot(*(B - a).T); n = max(2, int(L.max() / step) + 1)
        t = np.linspace(0, 1, n)[None, :, None]
        P = a[None, None, :] + t * (B - a)[:, None, :]
        return self.ok(P.reshape(-1, 2)).reshape(len(B), n).all(1)

    def sample(self, rng, n):
        out = []
        while len(out) < n:
            P = rng.uniform([0, 0], [self.nx * self.res, self.ny * self.res], (2 * n, 2))
            out.extend(P[self.ok(P)].tolist())
        return np.array(out[:n])


def prm(cs, start, goal, n, k, rng):
    t0 = time.perf_counter()
    V = np.vstack([start, goal, cs.sample(rng, n)])
    from scipy.spatial import cKDTree
    tree = cKDTree(V)
    adj = [[] for _ in range(len(V))]; nedge = 0
    for i in range(len(V)):
        d, J = tree.query(V[i], k + 1)
        for dj, j in zip(d[1:], J[1:]):
            if j > i or i not in [x for x, _ in adj[j]]:
                if cs.seg_ok(V[i], V[j]):
                    adj[i].append((j, dj)); adj[j].append((i, dj)); nedge += 1
    dist = np.full(len(V), np.inf); dist[0] = 0; par = {}; pq = [(0.0, 0)]; done = np.zeros(len(V), bool)
    while pq:
        d, u = heapq.heappop(pq)
        if done[u]: continue
        done[u] = True
        if u == 1: break
        for v, l in adj[u]:
            if d + l < dist[v]:
                dist[v] = d + l; par[v] = u; heapq.heappush(pq, (d + l, v))
    path = None
    if np.isfinite(dist[1]):
        path = [1]
        while path[-1] != 0: path.append(par[path[-1]])
        path = V[path[::-1]]
    return path, float(dist[1]), nedge, time.perf_counter() - t0, V


def rrt(cs, start, goal, rng, eta=1.0, bias=0.05, iters=20000, goal_tol=0.5, star=False, gamma=40.0, record=None):
    t0 = time.perf_counter()
    nmax = iters + 2
    V = np.zeros((nmax, 2)); V[0] = start; par = np.full(nmax, -1); cost = np.zeros(nmax); n = 1
    best_goal = None; best_cost = math.inf; hist = []
    W = np.array([cs.nx * cs.res, cs.ny * cs.res])
    for it in range(iters):
        if record and it in record:
            hist.append((it, cost[best_goal] + math.hypot(*(V[best_goal] - goal)) if best_goal is not None else math.inf))
        x = goal if rng.random() < bias else rng.uniform([0, 0], W)
        d = np.hypot(*(V[:n] - x).T); i = int(np.argmin(d))
        if d[i] < 1e-9: continue
        new = V[i] + (x - V[i]) * min(1.0, eta / d[i])
        if not cs.ok(new)[0] or not cs.seg_ok(V[i], new):
            continue
        p, c = i, cost[i] + math.hypot(*(new - V[i]))
        if star:
            rad = min(gamma * math.sqrt(math.log(n + 1) / (n + 1)), eta)
            dn = np.hypot(*(V[:n] - new).T); near = np.nonzero(dn <= rad)[0]
            okn = near[cs.seg_ok_many(new, V[near])].tolist()
            for j in okn:
                cj = cost[j] + dn[j]
                if cj < c: p, c = j, cj
        V[n] = new; par[n] = p; cost[n] = c; k = n; n += 1
        if star:
            for j in okn:
                cj = c + dn[j]
                if cj < cost[j] - 1e-9:
                    delta = cost[j] - cj; par[j] = k
                    # propagate cost decrease to descendants
                    stack = [j]; cost[j] = cj
                    while stack:
                        q = stack.pop()
                        ch = np.nonzero(par[:n] == q)[0]
                        for cc in ch:
                            cost[cc] -= delta; stack.append(cc)
        if math.hypot(*(new - goal)) < goal_tol and cs.seg_ok(new, goal):
            cg = c + math.hypot(*(new - goal))
            if cg < best_cost:
                best_cost, best_goal = cg, k
            if not star:
                break
        if star and best_goal is not None:
            # costs of the goal node may improve through rewiring
            best_cost = cost[best_goal] + math.hypot(*(V[best_goal] - goal))
    if record and iters in record:
        hist.append((iters, cost[best_goal] + math.hypot(*(V[best_goal] - goal)) if best_goal is not None else math.inf))
    path = None
    if best_goal is not None:
        idx = [best_goal]
        while par[idx[-1]] >= 0: idx.append(par[idx[-1]])
        path = np.vstack([V[idx[::-1]], goal])
        best_cost = float(np.sum(np.hypot(*np.diff(path, axis=0).T)))
    return path, best_cost, n, time.perf_counter() - t0, V[:n], par[:n], hist


def shortcut(cs, P):
    """Greedy line-of-sight shortcutting of a polyline."""
    out = [P[0]]; i = 0
    while i < len(P) - 1:
        j = len(P) - 1
        while j > i + 1 and not cs.seg_ok(P[i], P[j]):
            j -= 1
        out.append(P[j]); i = j
    return np.array(out)


# ============================================================ Dubins paths
def mod2pi(a):
    return a % (2 * math.pi)


def dubins(q0, q1, r):
    """All six Dubins words; returns dict word -> (total length, (t, p, q) in normalised units) or None."""
    dx, dy = q1[0] - q0[0], q1[1] - q0[1]
    D = math.hypot(dx, dy); d = D / r
    th = mod2pi(math.atan2(dy, dx))
    a, b = mod2pi(q0[2] - th), mod2pi(q1[2] - th)
    sa, sb, ca, cb, cab = math.sin(a), math.sin(b), math.cos(a), math.cos(b), math.cos(a - b)
    res = {}
    t = 2 + d * d - 2 * cab + 2 * d * (sa - sb)
    if t >= 0:
        tmp = math.atan2(cb - ca, d + sa - sb)
        res["LSL"] = (mod2pi(-a + tmp), math.sqrt(t), mod2pi(b - tmp))
    t = 2 + d * d - 2 * cab + 2 * d * (sb - sa)
    if t >= 0:
        tmp = math.atan2(ca - cb, d - sa + sb)
        res["RSR"] = (mod2pi(a - tmp), math.sqrt(t), mod2pi(-b + tmp))
    t = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
    if t >= 0:
        p = math.sqrt(t); tmp = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2.0, p)
        res["LSR"] = (mod2pi(-a + tmp), p, mod2pi(-mod2pi(b) + tmp))
    t = -2 + d * d + 2 * cab - 2 * d * (sa + sb)
    if t >= 0:
        p = math.sqrt(t); tmp = math.atan2(ca + cb, d - sa - sb) - math.atan2(2.0, p)
        res["RSL"] = (mod2pi(a - tmp), p, mod2pi(b - tmp))
    t = (6 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8
    if abs(t) <= 1:
        p = mod2pi(2 * math.pi - math.acos(t))
        tt = mod2pi(a - math.atan2(ca - cb, d - sa + sb) + p / 2)
        res["RLR"] = (tt, p, mod2pi(a - b - tt + p))
    t = (6 - d * d + 2 * cab + 2 * d * (sb - sa)) / 8
    if abs(t) <= 1:
        p = mod2pi(2 * math.pi - math.acos(t))
        tt = mod2pi(-a - math.atan2(ca - cb, d + sa - sb) + p / 2)
        res["LRL"] = (tt, p, mod2pi(mod2pi(b) - a - tt + p))
    return {k: (r * sum(v), v) for k, v in res.items()}


def dubins_sample(q0, word, seg, r, step=0.05):
    pts = [tuple(q0)]; x, y, th = q0
    for ch, s in zip(word, seg):
        L = s * r; n = max(1, int(L / step))
        for _ in range(n):
            ds = L / n
            if ch == "S":
                x += ds * math.cos(th); y += ds * math.sin(th)
            else:
                k = 1 / r if ch == "L" else -1 / r
                x += ds * math.cos(th + k * ds / 2); y += ds * math.sin(th + k * ds / 2); th += k * ds
            pts.append((x, y, th))
    return np.array(pts)
