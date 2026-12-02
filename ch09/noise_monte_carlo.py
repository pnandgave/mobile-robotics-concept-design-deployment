"""Chapter 9: Monte Carlo check of error propagation for a lidar point (Section 9.11).

Range r = 5 m and bearing 30 deg, with sigma_r = 20 mm and sigma_theta = 0.15 deg: compares
the linearised standard deviations of x and y with 20,000 random samples. Standard library only.
"""
import math, random

def p(label, value, unit="", fmt="{:.4g}"):
    print(f"{label:<45s} {fmt.format(value):>12s} {unit}")

deg = math.pi / 180
random.seed(1)
xs, ys = [], []
for _ in range(20000):
    rr = 5.0 + random.gauss(0, 0.02); th = 30 * deg + random.gauss(0, 0.15 * deg)
    xs.append(rr * math.cos(th)); ys.append(rr * math.sin(th))
mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
sx = math.sqrt(sum((x - mx) ** 2 for x in xs) / len(xs)); sy = math.sqrt(sum((y - my) ** 2 for y in ys) / len(ys))
th0 = 30 * deg
sx_lin = math.sqrt((math.cos(th0) * 0.02) ** 2 + (5 * math.sin(th0) * 0.15 * deg) ** 2)
sy_lin = math.sqrt((math.sin(th0) * 0.02) ** 2 + (5 * math.cos(th0) * 0.15 * deg) ** 2)
p("Linearised sigma_x", sx_lin * 1000, "mm"); p("Monte Carlo sigma_x", sx * 1000, "mm")
p("Linearised sigma_y", sy_lin * 1000, "mm"); p("Monte Carlo sigma_y", sy * 1000, "mm")
