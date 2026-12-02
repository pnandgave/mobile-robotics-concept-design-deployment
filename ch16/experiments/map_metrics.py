"""Judge SLAM maps and trajectories against the truth.

usage: map_metrics.py <map_yaml> <poses_csv> <tag>
The SLAM map frame starts at the robot's start pose, the dock
(3.0, 10.0, 0); estimates are shifted by that pose before comparison.
Map metrics:
  - occupied cells of the SLAM map: distance to the nearest true
    obstacle cell (accuracy);
  - true obstacle surface cells within 8 m of the driven route (seen
    from the aisles): fraction with a SLAM occupied cell within 0.10 m
    (completeness);
  - false free: SLAM free cells that are inside true obstacles.
Trajectory metrics: RMS and maximum position error of the SLAM pose
and of the wheel odometry against the ground truth.
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import yaml
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'ch13'))
from plan_lib import warehouse  # noqa: E402

O = os.path.join(HERE, '..', '_out')
START = (3.0, 10.0, 0.0)


def load_map(yaml_path):
    m = yaml.safe_load(open(yaml_path))
    img_path = m['image'] if os.path.isabs(m['image']) else os.path.join(
        os.path.dirname(yaml_path), m['image'])
    with open(img_path, 'rb') as f:
        magic = f.readline()
        line = f.readline()
        while line.startswith(b'#'):
            line = f.readline()
        w, h = map(int, line.split())
        f.readline()
        img = np.frombuffer(f.read(), np.uint8).reshape(h, w)
    img = img[::-1]                         # row 0 = min y
    p = (255.0 - img) / 255.0               # map_server convention, negate 0
    occ = p > m['occupied_thresh']
    free = p < m['free_thresh']
    return occ, free, m['resolution'], m['origin']


def main():
    yaml_path, poses_csv, tag = sys.argv[1:4]
    true_occ, _ = warehouse(0.05)
    dist_true = ndimage.distance_transform_edt(~true_occ) * 0.05
    occ, free, res, origin = load_map(yaml_path)
    ys, xs = np.nonzero(occ)
    c, s = math.cos(START[2]), math.sin(START[2])
    xm = origin[0] + (xs + 0.5) * res
    ym = origin[1] + (ys + 0.5) * res
    xw = START[0] + c * xm - s * ym
    yw = START[1] + s * xm + c * ym
    ci = np.clip((xw / 0.05).astype(int), 0, true_occ.shape[1] - 1)
    ri = np.clip((yw / 0.05).astype(int), 0, true_occ.shape[0] - 1)
    inside = (xw >= 0) & (xw < 60) & (yw >= 0) & (yw < 20)
    err = dist_true[ri, ci]
    err[~inside] = np.nan
    # SLAM occupied cells as a world grid, for completeness
    slam_occ_w = np.zeros_like(true_occ)
    slam_occ_w[ri[inside], ci[inside]] = True
    near_slam = ndimage.distance_transform_edt(~slam_occ_w) * 0.05 <= 0.10
    surface = true_occ & ndimage.binary_dilation(~true_occ)
    P = pd.read_csv(poses_csv)
    route = np.zeros_like(true_occ)
    rr = np.clip((P.y_gt / 0.05).astype(int), 0, true_occ.shape[0] - 1)
    cc = np.clip((P.x_gt / 0.05).astype(int), 0, true_occ.shape[1] - 1)
    route[rr, cc] = True
    seen = surface & (ndimage.distance_transform_edt(~route) * 0.05 <= 8.0)
    # false free: SLAM free cells inside true obstacles (more than 1 cell in)
    ysf, xsf = np.nonzero(free)
    xf = START[0] + origin[0] + (xsf + 0.5) * res
    yf = START[1] + origin[1] + (ysf + 0.5) * res
    okf = (xf >= 0) & (xf < 60) & (yf >= 0) & (yf < 20)
    deep = ndimage.binary_erosion(true_occ, iterations=2)
    ff = deep[(yf[okf] / 0.05).astype(int), (xf[okf] / 0.05).astype(int)]
    # trajectory
    out = dict(tag=tag, map_cells_occ=int(occ.sum()),
               occ_err_mean=float(np.nanmean(err)),
               occ_err_p95=float(np.nanpercentile(err, 95)),
               occ_within_0p1=float(np.nanmean(err <= 0.10)),
               completeness=float(near_slam[seen].mean()),
               false_free_cells=int(ff.sum()),
               map_size_m=[float(occ.shape[1] * res), float(occ.shape[0] * res)])
    for k in ('slam', 'odom'):
        if f'x_{k}' not in P:
            continue
        Q = P.dropna(subset=[f'x_{k}'])
        x = START[0] + c * Q[f'x_{k}'] - s * Q[f'y_{k}']
        y = START[1] + s * Q[f'x_{k}'] + c * Q[f'y_{k}']
        e = np.hypot(x - Q.x_gt, y - Q.y_gt)
        dth = np.degrees(np.abs(np.arctan2(np.sin(Q[f'th_{k}'] - Q.th_gt),
                                           np.cos(Q[f'th_{k}'] - Q.th_gt))))
        out[f'{k}_rms'] = float(np.sqrt(np.mean(e ** 2)))
        out[f'{k}_max'] = float(e.max())
        out[f'{k}_final'] = float(e.iloc[-1])
        out[f'{k}_yaw_rms_deg'] = float(np.sqrt(np.mean(dth ** 2)))
    dist_route = float(np.sum(np.hypot(np.diff(P.x_gt), np.diff(P.y_gt))))
    out['route_length'] = dist_route
    out['duration_sim'] = float(P.t.iloc[-1] - P.t.iloc[0])
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(O, f'map_metrics_{tag}.json'), 'w'),
              indent=1)


if __name__ == '__main__':
    main()
