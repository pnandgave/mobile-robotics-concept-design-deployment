"""Tabular Q-learning against breadth-first planning on the warehouse
grid, for Chapter 17 (author's own code).

Same 0.6 m grid as multirobot.py; the robot is a point that moves one
cell per step (0.6 s at 1.0 m/s). Reward -1 per step, episode ends at the
goal or after 3000 steps. Five seeds (0-4). After training, the gap in
rack row D that the learned route uses is blocked by a pallet, and the
learned policy is tested, then retrained from its old values.
Writes _out/learning.json and _out/learning_series.npz.
"""
import json
import os
import time

import numpy as np

import gridlib as mr              # grid, bfs, cell, nearest_free

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "_out")
os.makedirs(OUT, exist_ok=True)
ACTS = ((1, 0), (-1, 0), (0, 1), (0, -1))
START = mr.nearest_free(mr.cell(3.6, 10.2))
GOAL = mr.nearest_free(mr.cell(40.2, 16.8))
ALPHA, GAMMA, EPS = 0.5, 0.99, 0.1
MAX_STEPS = 3000


def step(free, s, a):
    n = (s[0] + ACTS[a][0], s[1] + ACTS[a][1])
    if not (0 <= n[0] < free.shape[0] and 0 <= n[1] < free.shape[1] and free[n]):
        n = s                                     # bumped: stays put
    return n, (0.0 if n == GOAL else -1.0), n == GOAL


def greedy_path(Q, free, limit=600):
    s, path = START, [START]
    for _ in range(limit):
        a = int(np.argmax(Q[s]))
        s, _, done = step(free, s, a)
        path.append(s)
        if done:
            return path, True
    return path, False


def train(Q, free, rng, episodes, optimum, log_every=10):
    steps_total, curve, first_opt = 0, [], None
    for ep in range(episodes):
        s = START
        for k in range(MAX_STEPS):
            a = int(rng.integers(4)) if rng.random() < EPS else int(np.argmax(Q[s] + 1e-9 * rng.random(4)))
            n, r, done = step(free, s, a)
            target = r + (0.0 if done else GAMMA * Q[n].max())
            Q[s][a] += ALPHA * (target - Q[s][a])
            s = n
            steps_total += 1
            if done:
                break
        curve.append(k + 1)
        if ep % log_every == 0 or ep == episodes - 1:
            p, ok = greedy_path(Q, free)
            if ok and len(p) - 1 <= 1.05 * optimum and first_opt is None:
                first_opt = (ep + 1, steps_total)
    return curve, first_opt, steps_total


free0 = mr.free.copy()
opt0 = int(mr.bfs(GOAL)[START])
# pallet in the gap of row D (x 29-31 m, y 15.0-16.2 m)
free1 = free0.copy()
for r in range(free1.shape[0]):
    for c in range(free1.shape[1]):
        x, y = (c + 0.5) * mr.RES, (r + 0.5) * mr.RES
        if 28.5 <= x <= 31.5 and 14.7 <= y <= 16.5:
            free1[r, c] = False
d1 = mr.bfs(GOAL)
# BFS on the blocked grid
mr_free_backup = mr.free
mr.free = free1
opt1 = int(mr.bfs(GOAL)[START])
t0 = time.perf_counter()
for _ in range(20):
    mr.bfs(GOAL)
t_bfs = (time.perf_counter() - t0) / 20
mr.free = mr_free_backup

runs = []
curves = []
for seed in range(5):
    rng = np.random.default_rng(seed)
    Q = np.zeros(free0.shape + (4,))
    t0 = time.perf_counter()
    curve, first_opt, n_steps = train(Q, free0, rng, 4000, opt0)
    t_train = time.perf_counter() - t0
    p0, ok0 = greedy_path(Q, free0)
    # does the learned route use the gap?
    uses_gap = any(28.5 <= (c + 0.5) * mr.RES <= 31.5 and 14.7 <= (r + 0.5) * mr.RES <= 16.5 for r, c in p0)
    p1, ok1 = greedy_path(Q, free1)
    stuck_at = p1[-1]
    Qr = Q.copy()
    curve_r, first_opt_r, n_steps_r = train(Qr, free1, rng, 4000, opt1)
    p2, ok2 = greedy_path(Qr, free1)
    runs.append(dict(seed=seed, train_time_s=round(t_train, 2), first_optimal=first_opt, steps_total=n_steps,
                     greedy_len=len(p0) - 1, ok=ok0, uses_gap=bool(uses_gap),
                     blocked_ok=ok1, blocked_end=[round((stuck_at[1] + 0.5) * mr.RES, 1),
                                                   round((stuck_at[0] + 0.5) * mr.RES, 1)],
                     retrain_first_optimal=first_opt_r, retrain_len=len(p2) - 1, retrain_ok=ok2))
    curves.append(curve + curve_r)
    if seed == 1:                  # first seed whose route uses the gap
        paths = dict(learned=[list(map(int, c)) for c in p0], blocked=[list(map(int, c)) for c in p1[:200]],
                     retrained=[list(map(int, c)) for c in p2])

eps_opt = [r["first_optimal"][0] for r in runs if r["first_optimal"]]
st_opt = [r["first_optimal"][1] for r in runs if r["first_optimal"]]
eps_ro = [r["retrain_first_optimal"][0] for r in runs if r["retrain_first_optimal"]]
st_ro = [r["retrain_first_optimal"][1] for r in runs if r["retrain_first_optimal"]]
res = dict(grid_free=int(free0.sum()), states_actions=int(free0.sum()) * 4, optimum_steps=opt0,
           optimum_blocked_steps=opt1, bfs_time_ms=round(t_bfs * 1000, 2), runs=runs,
           median_episodes_to_opt=float(np.median(eps_opt)), median_steps_to_opt=float(np.median(st_opt)),
           robot_hours_to_opt=round(float(np.median(st_opt)) * 0.6 / 3600, 2),
           median_retrain_episodes=float(np.median(eps_ro)) if eps_ro else None,
           median_retrain_steps=float(np.median(st_ro)) if st_ro else None,
           robot_hours_retrain=round(float(np.median(st_ro)) * 0.6 / 3600, 2) if st_ro else None)
json.dump(res, open(os.path.join(OUT, "learning.json"), "w"), indent=1)
json.dump(paths, open(os.path.join(OUT, "learning_paths.json"), "w"))
np.savez(os.path.join(OUT, "learning_series.npz"), curves=np.array(curves))
print(json.dumps(res, indent=1))
