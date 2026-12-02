"""Drive the robot along a fixed mapping route, as an operator would.

Pure pursuit on the simulator's ground-truth pose (the 'operator' sees
the robot); publishes TwistStamped to diff_drive_controller. Logs the
true pose, the wheel-odometry pose and the SLAM estimate (tf map ->
base_link) at 10 Hz to _out/<tag>_poses.csv.
usage: drive_route.py <tag> --ros-args -p use_sim_time:=true
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from tf2_ros import Buffer, TransformListener

OUT = Path(__file__).resolve().parents[1] / '_out'
TAG = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('-') \
    else 'map'
START = (3.0, 10.0)
ROUTE = [(3, 10), (8, 8.1), (51, 8.1), (57, 10), (51, 13.5), (8, 13.5),
         (8, 2.7), (51, 2.7), (51.5, 8.1), (30, 8.1), (30, 13.5),
         (8, 13.5), (8, 16.8), (40, 16.8), (8, 16.8), (5, 10), (3, 10)]
V, LD = 0.7, 1.0


def yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y),
                      1 - 2 * (q.y * q.y + q.z * q.z))


def densify(pts, step=0.1):
    out = []
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        n = max(1, int(math.hypot(x1 - x0, y1 - y0) / step))
        out += [(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n)
                for i in range(n)]
    return np.array(out + [pts[-1]])


class Driver(Node):

    def __init__(self):
        super().__init__('route_driver')
        self.pub = self.create_publisher(
            TwistStamped, '/diff_drive_controller/cmd_vel', 10)
        self.create_subscription(Odometry, '/ground_truth', self.on_gt, 20)
        self.create_subscription(Odometry, '/diff_drive_controller/odom',
                                 self.on_odom, 20)
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.gt = self.odom = self.offset = None
        self.path = densify(ROUTE)
        self.i = 0
        self.rows = []
        self.done = False
        self.create_timer(0.05, self.step)

    def on_gt(self, m):
        p = m.pose.pose
        if self.offset is None:       # ground truth starts at the origin?
            near0 = math.hypot(p.position.x, p.position.y) < 0.5
            self.offset = START if near0 else (0.0, 0.0)
        self.gt = (p.position.x + self.offset[0],
                   p.position.y + self.offset[1], yaw(p.orientation))

    def on_odom(self, m):
        p = m.pose.pose
        self.odom = (p.position.x, p.position.y, yaw(p.orientation))

    def step(self):
        if self.gt is None or self.done:
            return
        x, y, th = self.gt
        d = np.hypot(self.path[:, 0] - x, self.path[:, 1] - y)
        hi = min(len(self.path), self.i + 40)
        self.i += int(np.argmin(d[self.i:hi]))
        j = self.i
        while j + 1 < len(self.path) and d[j] < LD:
            j += 1
        dx, dy = self.path[j, 0] - x, self.path[j, 1] - y
        yl = -math.sin(th) * dx + math.cos(th) * dy
        xl = math.cos(th) * dx + math.sin(th) * dy
        L2 = max(dx * dx + dy * dy, 1e-6)
        k = 2 * yl / L2
        v = V if xl > 0.2 else 0.0          # turn on the spot if behind
        w = max(-1.0, min(1.0, v * k if v > 0 else math.copysign(0.8, yl)))
        end = self.i >= len(self.path) - 3 and d[-1] < 0.15
        if end:
            v = w = 0.0
            self.done = True
        m = TwistStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.twist.linear.x, m.twist.angular.z = v, w
        self.pub.publish(m)
        row = [self.get_clock().now().nanoseconds * 1e-9, x, y, th]
        row += list(self.odom) if self.odom else [math.nan] * 3
        try:
            t = self.tf.lookup_transform('map', 'base_link',
                                         rclpy.time.Time())
            row += [t.transform.translation.x, t.transform.translation.y,
                    yaw(t.transform.rotation)]
        except Exception:  # noqa: BLE001
            row += [math.nan] * 3
        if not self.rows or row[0] - self.rows[-1][0] >= 0.099:
            self.rows.append(row)


def main():
    rclpy.init()
    n = Driver()
    while rclpy.ok() and not n.done:
        rclpy.spin_once(n, timeout_sec=0.1)
    with open(OUT / f'{TAG}_poses.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t', 'x_gt', 'y_gt', 'th_gt', 'x_odom', 'y_odom',
                    'th_odom', 'x_slam', 'y_slam', 'th_slam'])
        w.writerows(n.rows)
    print('route finished, rows', len(n.rows), 'offset', n.offset)
    rclpy.shutdown()


if __name__ == '__main__':
    main()
