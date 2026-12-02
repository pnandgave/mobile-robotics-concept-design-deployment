"""Multi-robot calculations for Chapter 17 (author's own code).

1. Task allocation: greedy against optimal (Hungarian method, SciPy's
   linear_sum_assignment) with travel distances from breadth-first search
   on the 0.6 m warehouse grid of gridlib.py; one fixed case and 500
   random cases (seed 17).
2. Prioritised planning in space-time for three robots that share aisle 4,
   against independent planning. Robots are points on the 0.6 m grid that
   must stay at least two cells apart in x or y (about 1.2 m), so two
   robots cannot pass in the 1.2 m aisle. One move or wait per 0.6 s step
   (1.0 m/s).
Writes _out/multirobot.json and _out/multirobot_paths.json.
"""
import heapq
import json
import os

import numpy as np
from scipy.optimize import linear_sum_assignment

from gridlib import RES, NX, NY, free, cell, bfs, nearest_free

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "_out")
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------ allocation
def alloc(robots, tasks):
    D = np.array([[bfs(nearest_free(cell(*r)))[nearest_free(cell(*t))] * RES for t in tasks] for r in robots])
    ri, ti = linear_sum_assignment(D)
    opt = D[ri, ti].sum()
    # greedy: tasks in list order, each to the nearest robot still free
    used, g = set(), 0.0
    for j in range(len(tasks)):
        i = min((i for i in range(len(robots)) if i not in used), key=lambda i: D[i, j])
        used.add(i)
        g += D[i, j]
    return D, opt, g, list(zip(ri.tolist(), ti.tolist()))


robots = [(3.0, 10.0), (20.0, 13.5), (45.0, 8.1), (57.0, 12.0)]
tasks = [(40.0, 16.8), (15.0, 2.7), (25.0, 8.1), (52.0, 13.5)]
D, opt, gre, pairs = alloc(robots, tasks)
res = {"grid": dict(res=RES, nx=NX, ny=NY, free_cells=int(free.sum())),
       "alloc_case": dict(robots=robots, tasks=tasks, D=np.round(D, 1).tolist(), optimal=round(opt, 1),
                          greedy=round(gre, 1), pairs=pairs)}

# random instances: precompute distance fields from a set of free cells
rng = np.random.default_rng(17)
fc = np.argwhere(free)
gaps, opts, gres = [], [], []
cache = {}
for k in range(500):
    pick = fc[rng.choice(len(fc), 8, replace=False)]
    R, T = [tuple(p) for p in pick[:4]], [tuple(p) for p in pick[4:]]
    M = np.zeros((4, 4))
    for i, r in enumerate(R):
        if r not in cache:
            cache[r] = bfs(r)
        for j, t in enumerate(T):
            M[i, j] = cache[r][t] * RES
    ri, ti = linear_sum_assignment(M)
    o = M[ri, ti].sum()
    used, g = set(), 0.0
    for j in range(4):
        i = min((i for i in range(4) if i not in used), key=lambda i: M[i, j])
        used.add(i)
        g += M[i, j]
    opts.append(o); gres.append(g); gaps.append(g / o - 1)
gaps = np.array(gaps)
res["alloc_random"] = dict(n=500, mean_gap=round(float(gaps.mean()), 4), median_gap=round(float(np.median(gaps)), 4),
                           p90_gap=round(float(np.percentile(gaps, 90)), 4), max_gap=round(float(gaps.max()), 4),
                           frac_greedy_optimal=round(float((gaps < 1e-9).mean()), 3))


# ------------------------------------------------------------ space-time planning
def sep_ok(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1])) >= 2


def st_astar(start, goal, reserved, horizon=400, t0=0):
    """Space-time A*: reserved is a list of other robots' paths (lists of
    cells; a robot stays at its last cell after arriving). The robot
    waits at its start until step t0."""
    h = bfs(goal)

    def others(t):
        return [p[min(t, len(p) - 1)] for p in reserved]
    open_ = [(h[start], 0, start, None)]
    seen = {}
    parent = {}
    while open_:
        f, t, c, par = heapq.heappop(open_)
        if (c, t) in seen:
            continue
        seen[(c, t)] = True
        parent[(c, t)] = par
        if c == goal and t >= t0:
            # goal must stay safe for the rest of the others' plans
            T_end = max([len(p) for p in reserved] + [t + 1])
            if all(sep_ok(goal, o) for tt in range(t, T_end + 1) for o in others(tt)):
                path = [(c, t)]
                while parent[path[-1]] is not None:
                    path.append(parent[path[-1]])
                return [p[0] for p in reversed(path)]
        if t >= horizon:
            continue
        moves = ((0, 0),) if t < t0 else ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
        for dr, dc in moves:
            n = (c[0] + dr, c[1] + dc)
            if not (0 <= n[0] < NY and 0 <= n[1] < NX and free[n]):
                continue
            if (n, t + 1) in seen:
                continue
            if not all(sep_ok(n, o) for o in others(t + 1)):
                continue
            heapq.heappush(open_, (t + 1 + h[n], t + 1, n, (c, t)))
    return None


def plain_path(start, goal, t0=0):
    return st_astar(start, goal, [], t0=t0)


def conflicts(paths):
    T = max(len(p) for p in paths)
    bad = 0
    first = None
    for t in range(T):
        pos = [p[min(t, len(p) - 1)] for p in paths]
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                if not sep_ok(pos[i], pos[j]):
                    bad += 1
                    if first is None:
                        first = (t, i, j, pos[i], pos[j])
    return bad, first


starts = {"R1": (3.6, 10.2), "R2": (44.4, 16.8), "R3": (55.2, 12.0)}
goals = {"R1": (40.2, 16.8), "R2": (4.2, 14.4), "R3": (25.2, 13.5)}
T0 = {"R1": 0, "R2": 40, "R3": 0}      # R2 finishes picking at step 40 (24 s)
S = {k: nearest_free(cell(*v)) for k, v in starts.items()}
Gs = {k: nearest_free(cell(*v)) for k, v in goals.items()}
indep = {k: plain_path(S[k], Gs[k], T0[k]) for k in S}
nb, first = conflicts(list(indep.values()))
out = {"independent": {k: len(p) - 1 for k, p in indep.items()}, "independent_conflict_steps": nb,
       "first_conflict": None if first is None else dict(t=first[0], pair=[list(S)[first[1]], list(S)[first[2]]],
                                                        a=[float(first[3][1] * RES), float(first[3][0] * RES)],
                                                        b=[float(first[4][1] * RES), float(first[4][0] * RES)])}
orders = [("R1", "R2", "R3"), ("R2", "R1", "R3")]
paths_store = {"independent": {k: [[int(c[0]), int(c[1])] for c in p] for k, p in indep.items()}}
for order in orders:
    done = []
    P = {}
    for k in order:
        p = st_astar(S[k], Gs[k], done, t0=T0[k])
        P[k] = p
        done.append(p)
    nb2, _ = conflicts(list(P.values()))
    lens = {k: len(p) - 1 for k, p in P.items()}
    delay = {k: lens[k] - out["independent"][k] for k in P}
    out["order_" + "".join(order)] = dict(steps=lens, delay_steps=delay, conflicts=nb2,
                                         makespan_s=round(max(lens.values()) * RES, 1),
                                         sum_s=round(sum(lens.values()) * RES, 1),
                                         total_delay_s=round(sum(delay.values()) * RES, 1))
    paths_store["order_" + "".join(order)] = {k: [[int(c[0]), int(c[1])] for c in p] for k, p in P.items()}
out["independent_sum_s"] = round(sum(out["independent"].values()) * RES, 1)
res["prioritised"] = out
json.dump(res, open(os.path.join(OUT, "multirobot.json"), "w"), indent=1)
json.dump(dict(paths=paths_store, starts={k: list(map(int, v)) for k, v in S.items()},
               goals={k: list(map(int, v)) for k, v in Gs.items()}, res=RES),
          open(os.path.join(OUT, "multirobot_paths.json"), "w"))
print(json.dumps(res, indent=1))
