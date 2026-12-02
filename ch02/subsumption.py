"""Example 2.3: a three-layer subsumption controller for a point robot.  python3 subsumption.py

Layers, highest priority first (a higher layer that produces a command suppresses those below):
  2 halt   : nearest obstacle reading < D_HALT, or goal reached -> stop
  1 avoid  : nearest reading in the front sector < D_AVOID -> slow down and turn away
  0 seek   : drive towards the goal
Three range readings at -30, 0 and +30 degrees, range limit 2 m. Unicycle model, Euler steps.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "_out")
os.makedirs(OUT, exist_ok=True)

DT, V_SEEK, V_AVOID, W_AVOID, K_HEAD = 0.05, 0.5, 0.25, 1.2, 1.5
D_AVOID, D_HALT, R_MAX = 0.9, 0.25, 2.0
GOAL = (8.0, 0.0)
RAYS = (-math.radians(30), 0.0, math.radians(30))


def ray_circle(x, y, th, cx, cy, r):
    dx, dy = math.cos(th), math.sin(th)
    fx, fy = x - cx, y - cy
    b = fx * dx + fy * dy
    c = fx * fx + fy * fy - r * r
    disc = b * b - c
    if disc < 0:
        return R_MAX
    t = -b - math.sqrt(disc)
    return t if 0 < t < R_MAX else R_MAX


def ranges(x, y, th, obstacles):
    return [min(ray_circle(x, y, th + a, *o) for o in obstacles) for a in RAYS]


def seek(x, y, th):
    err = math.atan2(GOAL[1] - y, GOAL[0] - x) - th
    err = math.atan2(math.sin(err), math.cos(err))
    return V_SEEK, K_HEAD * err


def avoid(r):
    if min(r) < D_AVOID:
        # turn away from the side whose reading is shorter
        return V_AVOID, (W_AVOID if r[0] < r[2] else -W_AVOID)
    return None


def halt(r, x, y):
    if min(r) < D_HALT or math.hypot(GOAL[0] - x, GOAL[1] - y) < 0.1:
        return 0.0, 0.0
    return None


def run(obstacles, x=0.0, y=0.0, th=0.0, t_end=40.0, hold=0.0):
    """hold: once avoid has fired, keep its last command for this many seconds (0 = pure subsumption)."""
    log = []
    t = 0.0
    held, t_hold = None, 0.0
    while t < t_end:
        r = ranges(x, y, th, obstacles)
        a = avoid(r)
        if a is not None:
            held, t_hold = a, hold
        elif t_hold > 1e-9:
            a, t_hold = held, t_hold - DT
        for layer, cmd in ((2, halt(r, x, y)), (1, a), (0, seek(x, y, th))):
            if cmd is not None:
                break
        v, w = cmd
        log.append((round(t, 3), x, y, th, layer, min(r)))
        if layer == 2:
            break
        x += v * math.cos(th) * DT
        y += v * math.sin(th) * DT
        th += w * DT
        t += DT
    return log


def summary(log, obstacles):
    n = len(log)
    share = {k: sum(1 for e in log if e[4] == k) / n for k in (0, 1, 2)}
    switches = sum(1 for a, b in zip(log, log[1:]) if a[4] != b[4])
    return dict(t_end=log[-1][0], x_end=log[-1][1], y_end=log[-1][2], share=share, switches=switches,
                min_ray=min(e[5] for e in log),
                min_clear=min(min(math.hypot(e[1] - cx, e[2] - cy) - r for cx, cy, r in obstacles) for e in log),
                goal_dist=math.hypot(GOAL[0] - log[-1][1], GOAL[1] - log[-1][2]), max_dev=max(abs(e[2]) for e in log),
                path_len=sum(math.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(log, log[1:])))


SCENES = {"single": [(4.0, 0.15, 0.4)],
          "trap": [(4.0, -0.7, 0.35), (4.0, 0.0, 0.35), (4.0, 0.7, 0.35), (3.4, 1.1, 0.35), (3.4, -1.1, 0.35)]}


def main():
    res = {}
    for name, obs in SCENES.items():
        log = run(obs, t_end=60.0)
        s = summary(log, obs)
        res[name] = dict(summary=s, log=log, obstacles=obs)
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items() if k != "share"},
              {k: round(v, 3) for k, v in s["share"].items()})
    log = run(SCENES["single"], t_end=60.0, hold=0.5)
    s = summary(log, SCENES["single"])
    res["single_hold"] = dict(summary=s, log=log, obstacles=SCENES["single"])
    print("single, avoid held 0.5 s", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items() if k != "share"})
    json.dump(res, open(os.path.join(OUT, "subsumption.json"), "w"))


if __name__ == "__main__":
    main()
