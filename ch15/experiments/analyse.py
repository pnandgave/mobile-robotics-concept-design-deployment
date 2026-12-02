"""Reduce the logs in _out/ to the numbers used in Chapter 15."""
import glob
import json
import math
import os
import re

import numpy as np
import pandas as pd

O = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_out')
R = {}


def rd(name, sub=''):
    return pd.read_csv(os.path.join(O, sub, name))


# step test (mock and Gazebo)
for tag in ['mock', 'gz']:
    d = rd(f'{tag}_step.csv')
    on = d[d.v_cmd == 1.0].t.min()
    off = d[(d.t > on) & (d.v_cmd == 0.0)].t.min()
    vw = d.wl * 0.075                             # rim speed, left wheel
    t_full = d[(d.t > on) & (vw >= 0.999)].t.min()
    t_stop = d[(d.t > off) & (vw.abs() < 1e-6)].t.min()
    x_off = np.interp(off, d.t, d.x)
    R[f'{tag}_step'] = dict(
        t_ramp=round(t_full - on, 2), t_stop=round(t_stop - off, 2),
        d_stop=round(d.x.iloc[-1] - x_off, 3),
        x_end=round(d.x.iloc[-1], 4),
        x_gt_end=round(d.x_gt.iloc[-1], 4) if 'x_gt' in d else None)

# arc: radius from a circle fit, wheel speeds, yaw rates
for tag, sub in [('mock', ''), ('gz', ''), ('gzcyl', 'gz_cylinder_wheels')]:
    fn = 'gz_arc.csv' if tag.startswith('gz') else 'mock_arc.csv'
    d = rd(fn, sub)
    s = d[(d.t > 3) & (d.t < 24)]
    out = {}
    for xc, yc, thc, key in [('x', 'y', 'theta', 'odom'),
                             ('x_gt', 'y_gt', 'th_gt', 'gt')]:
        if xc not in s:
            continue
        A = np.c_[2 * s[xc], 2 * s[yc], np.ones(len(s))]
        b = s[xc] ** 2 + s[yc] ** 2
        cx, cy, c = np.linalg.lstsq(A, b, rcond=None)[0]
        out[f'R_{key}'] = round(float(math.sqrt(c + cx * cx + cy * cy)), 4)
        out[f'w_{key}'] = round(float(np.polyfit(
            s.t, np.unwrap(s[thc]), 1)[0]), 4)
    out['wl'] = round(float(s.wl.median()), 4)
    out['wr'] = round(float(s.wr.median()), 4)
    R[f'{tag}_arc'] = out
R['gzcyl_arc']['B_eff'] = round(
    0.50 * R['gzcyl_arc']['w_odom'] / R['gzcyl_arc']['w_gt'], 4)

# command time-out
for tag in ['mock', 'gz']:
    d = rd(f'{tag}_timeout.csv')
    last = d[d.v_cmd.notna()].t.max()
    vw = d.wl * 0.075
    t_dec = d[(d.t > last) & (vw < 0.4999)].t.min()
    t_stop = d[(d.t > last) & (vw.abs() < 1e-6)].t.min()
    R[f'{tag}_timeout'] = dict(
        t_last=round(last, 3), delay=round(t_dec - last, 2),
        t_stop_after_last=round(t_stop - last, 2),
        d_after_last=round(d.x.iloc[-1] - np.interp(last, d.t, d.x), 3))

# wall push (Gazebo)
d = rd('gz_wall.csv')
R['gz_wall'] = dict(x_odom=round(d.x.iloc[-1], 3),
                    x_gt=round(d.x_gt.iloc[-1], 3),
                    err=round(d.x.iloc[-1] - d.x_gt.iloc[-1], 3),
                    r_min_valid=round(float(d.r_ahead[np.isfinite(
                        d.r_ahead)].min()), 3))

# latency
lat = {}
for f in sorted(glob.glob(os.path.join(O, 'latency', '*.json'))):
    if 'rep' in f:
        continue
    k = os.path.basename(f)[:-5]
    lat[k] = json.load(open(f))
R['latency'] = lat

# real-time factor of the Gazebo run (1 ms steps)
t = open(os.path.join(O, 'gz_clock_hz.txt')).read()
hz = [float(x) for x in re.findall(r'average rate: ([\d.]+)', t)]
R['gz_rtf'] = round(hz[-1] * 0.001, 2)
print(json.dumps(R, indent=1))
json.dump(R, open(os.path.join(O, 'ch15.json'), 'w'), indent=1)
