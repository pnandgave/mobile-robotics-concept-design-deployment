"""Write the Chapter 13 warehouse grid as a Nav2 map (PGM + YAML), 0.05 m cells.

This is the 'true' map used for the planner comparison and as the
reference against which the SLAM maps are judged.
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'ch13'))
from plan_lib import warehouse  # noqa: E402

occ, _ = warehouse(0.05)
img = np.where(occ, 0, 254).astype(np.uint8)[::-1]   # row 0 = top (max y)
d = os.path.join(HERE, 'amr_navigation', 'maps')
with open(os.path.join(d, 'warehouse_true.pgm'), 'wb') as f:
    f.write(f'P5\n{img.shape[1]} {img.shape[0]}\n255\n'.encode())
    f.write(img.tobytes())
with open(os.path.join(d, 'warehouse_true.yaml'), 'w') as f:
    f.write('image: warehouse_true.pgm\nmode: trinary\nresolution: 0.05\n'
            'origin: [0.0, 0.0, 0.0]\nnegate: 0\noccupied_thresh: 0.65\n'
            'free_thresh: 0.25\n')
print(img.shape, 'occupied cells', int(occ.sum()))
