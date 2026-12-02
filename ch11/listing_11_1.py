import math

# inverse sensor model and clamping limits, as log-odds
L_HIT, L_MISS = math.log(0.7 / 0.3), math.log(0.4 / 0.6)
L_MIN, L_MAX = math.log(0.12 / 0.88), math.log(0.97 / 0.03)
RES = 0.05                                  # cell size, m

def bresenham(i0, j0, i1, j1):
    cells, dx, dy = [], abs(i1 - i0), -abs(j1 - j0)
    sx = 1 if i0 < i1 else -1
    sy = 1 if j0 < j1 else -1
    err = dx + dy
    while True:
        cells.append((i0, j0))
        if (i0, j0) == (i1, j1):
            return cells
        e2 = 2 * err
        if e2 >= dy:
            err += dy; i0 += sx
        if e2 <= dx:
            err += dx; j0 += sy

def update(grid, x, y, theta, ranges, angles, max_range):
    """Add a scan taken at pose (x, y, theta) to a dict of log-odds."""
    i0, j0 = int(x / RES), int(y / RES)
    for r, a in zip(ranges, angles):
        ex = x + r * math.cos(theta + a)
        ey = y + r * math.sin(theta + a)
        cells = bresenham(i0, j0, int(ex / RES), int(ey / RES))
        for c in cells[:-1]:                # cells the beam passed
            grid[c] = max(L_MIN, grid.get(c, 0.0) + L_MISS)
        if r < max_range:                   # cell the beam hit
            c = cells[-1]
            grid[c] = min(L_MAX, grid.get(c, 0.0) + L_HIT)

grid = {}
update(grid, 1.0, 1.0, 0.0, [2.0], [0.0], 10.0)  # wall 2 m ahead
p_hit = 1 - 1 / (1 + math.exp(grid[(60, 20)]))
print(len(grid), round(p_hit, 3))
# prints: 41 0.7
