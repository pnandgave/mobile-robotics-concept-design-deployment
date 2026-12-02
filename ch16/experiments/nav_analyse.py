"""Summarise Nav2 mission runs (nav_<tag>.csv / .json) against the truth.

Clearance: smallest distance from the robot's footprint (0.90 m x
0.60 m rectangle, sampled every 0.05 m along its edge) to the true
obstacles. Localisation error: AMCL estimate (map -> base_link) against
the ground truth.
usage: nav_analyse.py <tag> [<tag> ...]
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'ch13'))
from plan_lib import warehouse  # noqa: E402

O = os.path.join(HERE, '..', '_out')
occ, _ = warehouse(0.05)
dist = ndimage.distance_transform_edt(~occ) * 0.05
xs = np.arange(-0.45, 0.4501, 0.05)
ys = np.arange(-0.30, 0.3001, 0.05)
EDGE = np.array([(x, -0.3) for x in xs] + [(x, 0.3) for x in xs]
                + [(-0.45, y) for y in ys] + [(0.45, y) for y in ys])


def footprint_clearance(x, y, th):
    c, s = math.cos(th), math.sin(th)
    px = x + c * EDGE[:, 0] - s * EDGE[:, 1]
    py = y + s * EDGE[:, 0] + c * EDGE[:, 1]
    ci = np.clip((px / 0.05).astype(int), 0, occ.shape[1] - 1)
    ri = np.clip((py / 0.05).astype(int), 0, occ.shape[0] - 1)
    return float(dist[ri, ci].min())


def summarise(tag):
    d = pd.read_csv(os.path.join(O, f'nav_{tag}.csv'))
    meta = json.load(open(os.path.join(O, f'nav_{tag}.json')))
    d = d[d.leg.notna()]
    out = dict(tag=tag, controller=meta['controller'], planner=meta['planner'],
               init=meta['init'], legs=[])
    for leg in meta['legs']:
        s = d[d.leg == leg['leg']]
        if s.empty:
            continue
        L = float(np.sum(np.hypot(np.diff(s.x_gt), np.diff(s.y_gt))))
        clr = [footprint_clearance(*r) for r in
               s[['x_gt', 'y_gt', 'th_gt']].values]
        e = np.hypot(s.x_est - s.x_gt, s.y_est - s.y_gt)
        lat = np.abs(s.v_gt * s.w_gt)
        out['legs'].append(dict(
            leg=leg['leg'], status=leg.get('status'), time=leg.get('time'),
            recoveries=leg.get('recoveries'), final_error=leg.get('final_error'),
            length=L, mean_speed=L / leg['time'] if leg.get('time') else None,
            v_max=float(s.v_gt.max()), clearance_min=float(min(clr)),
            lat_acc_max=float(lat.quantile(0.99)),
            loc_rms=float(np.sqrt(np.nanmean(e ** 2))),
            loc_max=float(np.nanmax(e))))
    tot = out['legs']
    out['total_time'] = sum(l['time'] or 0 for l in tot)
    out['total_length'] = sum(l['length'] for l in tot)
    out['all_succeeded'] = all(l['status'] == 4 for l in tot)
    return out


if __name__ == '__main__':
    res = [summarise(t) for t in sys.argv[1:]]
    for r in res:
        print(r['tag'], 'ok' if r['all_succeeded'] else 'FAIL',
              f"T={r['total_time']:.1f}s L={r['total_length']:.1f}m")
        for l in r['legs']:
            print('  ', {k: (round(v, 3) if isinstance(v, float) else v)
                         for k, v in l.items()})
        json.dump(r, open(os.path.join(O, f"navsum_{r['tag']}.json"), 'w'),
                  indent=1)
