"""Summarise the Nav2 planner comparison (planners_<tag>.json).

Clearance is measured from each path point to the nearest obstacle of
the TRUE map (Chapter 13 grid), minus nothing: a robot of inscribed
radius 0.30 m needs > 0.30 m. Turning is the total absolute heading
change along the path, a measure of how much the robot must steer.
"""
import json
import math
import os
import sys

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'ch13'))
from plan_lib import warehouse  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else 'true'
O = os.path.join(HERE, '..', '_out')
occ, _ = warehouse(0.05)
dist = ndimage.distance_transform_edt(~occ) * 0.05


def clearance(p):
    c = np.clip((p[:, 0] / 0.05).astype(int), 0, occ.shape[1] - 1)
    r = np.clip((p[:, 1] / 0.05).astype(int), 0, occ.shape[0] - 1)
    return dist[r, c]


def turning(p):
    d = np.diff(p, axis=0)
    d = d[np.hypot(*d.T) > 1e-6]
    h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    return float(np.degrees(np.sum(np.abs(np.diff(h)))))


res = json.load(open(os.path.join(O, f'planners_{TAG}.json')))
out = {}
for r in res:
    key = (r['route'], r['planner'])
    o = out.setdefault(key, dict(times=[], length=None))
    if r.get('ok'):
        o['times'].append(r['planning_time'])
        o['length'] = r['length']
    if 'path' in r:
        p = np.array(r['path'])
        c = clearance(p)
        o['clear_min'] = float(c.min())
        o['clear_mean'] = float(c.mean())
        o['turning_deg'] = turning(p)
summary = []
for (route, pl), o in out.items():
    summary.append(dict(route=route, planner=pl, length=o['length'],
                        time_med=float(np.median(o['times'])),
                        clear_min=o.get('clear_min'),
                        clear_mean=o.get('clear_mean'),
                        turning_deg=o.get('turning_deg')))
    print(f"{route:10s} {pl:12s} L={o['length']:.2f} t={np.median(o['times'])*1000:.0f} ms "
          f"cmin={o.get('clear_min', 0):.2f} cmean={o.get('clear_mean', 0):.2f} turn={o.get('turning_deg', 0):.0f}")
json.dump(summary, open(os.path.join(O, f'planners_{TAG}_summary.json'), 'w'), indent=1)
