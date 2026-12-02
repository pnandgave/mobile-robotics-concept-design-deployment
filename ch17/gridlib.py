"""Warehouse grid shared by multirobot.py and learning.py (author's own code).

0.6 m cells over the Chapter 13 warehouse; a cell is blocked if its
centre lies within 0.3 m (half the robot width) of a rack or wall, so the
robot can be treated as a point. 4-connected moves.
"""
import os
import sys
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ch13"))
from plan_lib import warehouse  # noqa: E402

RES = 0.6
_, RECTS = warehouse(0.05)
NX, NY = int(60 / RES), int(20 / RES)          # 100 x 33
free = np.ones((NY, NX), bool)
free[0, :] = free[-1, :] = free[:, 0] = free[:, -1] = False
yc = (np.arange(NY) + 0.5) * RES
xc = (np.arange(NX) + 0.5) * RES
for (x0, y0, x1, y1) in RECTS:
    # a cell is blocked if its centre lies within 0.3 m (half a robot width)
    # of the rack: the robot is a point on this grid
    m = ((xc[None, :] > x0 - 0.3) & (xc[None, :] < x1 + 0.3) &
         (yc[:, None] > y0 - 0.3) & (yc[:, None] < y1 + 0.3))
    free[m] = False


def cell(x, y):
    return (int(y / RES), int(x / RES))


def bfs(start):
    d = np.full(free.shape, np.inf)
    d[start] = 0
    q = deque([start])
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < NY and 0 <= cc < NX and free[rr, cc] and d[rr, cc] == np.inf:
                d[rr, cc] = d[r, c] + 1
                q.append((rr, cc))
    return d


def nearest_free(c):
    r0, c0 = c
    best = None
    for r in range(NY):
        for cc in range(NX):
            if free[r, cc]:
                dd = abs(r - r0) + abs(cc - c0)
                if best is None or dd < best[0]:
                    best = (dd, (r, cc))
    return best[1]


