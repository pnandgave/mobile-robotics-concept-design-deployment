import math

def pure_pursuit(pose, path, i, Ld):
    """Return (curvature, nearest index) for a unicycle at pose."""
    x, y, th = pose
    dist = lambda p: math.hypot(p[0] - x, p[1] - y)
    # move the nearest-point index forward along the path
    while i + 1 < len(path) and dist(path[i + 1]) <= dist(path[i]):
        i += 1
    j = i                                    # look-ahead point
    while j + 1 < len(path) and dist(path[j]) < Ld:
        j += 1
    dx, dy = path[j][0] - x, path[j][1] - y
    y_l = -math.sin(th) * dx + math.cos(th) * dy   # lateral offset
    L = max(math.hypot(dx, dy), 1e-6)
    return 2.0 * y_l / L ** 2, i

# path: 6 m straight along x, then a quarter circle of radius 2 m
path = [(0.05 * k, 0.0) for k in range(121)]
path += [(6 + 2 * math.sin(a * math.pi / 200),
          2 - 2 * math.cos(a * math.pi / 200)) for a in range(1, 101)]

pose, v, dt, i, worst = (0.0, -0.3, 0.0), 0.8, 0.05, 0, 0.0
for k in range(300):
    kappa, i = pure_pursuit(pose, path, i, Ld=1.0)
    if i >= len(path) - 2:                   # end of the path
        break
    x, y, th = pose
    pose = (x + v * dt * math.cos(th), y + v * dt * math.sin(th),
            th + v * kappa * dt)
    if k >= 100:                             # after the approach
        x, y, _ = pose
        d = min(math.hypot(px - x, py - y) for px, py in path)
        worst = max(worst, d)
print(round(worst, 3))
# prints: 0.049
