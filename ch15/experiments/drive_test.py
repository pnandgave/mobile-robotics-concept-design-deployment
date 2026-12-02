"""Exercise diff_drive_controller of the running example.

Run while control_mock.launch.py (mock hardware) or sim_gz.launch.py
(Gazebo) is running. Writes CSV logs to ch15/_out/<tag>_*.csv.
Tests: (1) speed step with limits, (2) circular arc, (3) command
time-out, (4) in Gazebo only, pushing against a wall, plus wheel speeds and selected transforms.
"""
import csv
import math
import sys
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState, LaserScan
from tf2_ros import Buffer, TransformListener

OUT = Path(__file__).resolve().parents[1] / '_out'
TAG = sys.argv[1] if len(sys.argv) > 1 else 'mock'
GT_TOPIC = sys.argv[2] if len(sys.argv) > 2 else None


def yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y),
                      1 - 2 * (q.y * q.y + q.z * q.z))


class Tester(Node):

    def __init__(self):
        super().__init__('drive_tester')
        self.pub = self.create_publisher(
            TwistStamped, '/diff_drive_controller/cmd_vel', 10)
        self.create_subscription(Odometry, '/diff_drive_controller/odom',
                                 self.on_odom, 50)
        self.create_subscription(JointState, '/joint_states',
                                 self.on_joints, 50)
        if GT_TOPIC:
            self.create_subscription(Odometry, GT_TOPIC, self.on_gt, 50)
            self.create_subscription(LaserScan, '/laser_front/scan',
                                     self.on_scan, 10)
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)
        self.odom = None
        self.gt = None
        self.r_ahead = float('nan')
        self.joints = {}
        self.rows = []
        self.t0 = None

    def on_odom(self, m):
        self.odom = m

    def on_gt(self, m):
        self.gt = m

    def on_scan(self, m):
        i = round((0.0 - m.angle_min) / m.angle_increment)
        self.r_ahead = min(m.ranges[i - 2:i + 3])     # beams near 0 deg

    def on_joints(self, m):
        for n, v in zip(m.name, m.velocity):
            self.joints[n] = v

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def send(self, v, w):
        m = TwistStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'base_link'
        m.twist.linear.x = v
        m.twist.angular.z = w
        self.pub.publish(m)

    def spin_for(self, dt, cmd=None, rate=20.0):
        """Spin for dt seconds; publish cmd at rate unless cmd is None."""
        end = self.now() + dt
        nxt = self.now()
        while self.now() < end:
            if cmd is not None and self.now() >= nxt:
                self.send(*cmd)
                nxt += 1.0 / rate
            rclpy.spin_once(self, timeout_sec=0.005)
            self.log(cmd)

    def log(self, cmd):
        if self.odom is None:
            return
        t = self.now() - self.t0
        if self.rows and t - self.rows[-1][0] < 0.019:
            return
        p = self.odom.pose.pose
        tw = self.odom.twist.twist
        row = [t, cmd[0] if cmd else float('nan'),
               cmd[1] if cmd else float('nan'),
               p.position.x, p.position.y, yaw(p.orientation),
               tw.linear.x, tw.angular.z,
               self.joints.get('left_wheel_joint', float('nan')),
               self.joints.get('right_wheel_joint', float('nan'))]
        if self.gt is not None:
            g = self.gt.pose.pose
            row += [g.position.x, g.position.y, yaw(g.orientation),
                    self.r_ahead]
        self.rows.append(row)

    def save(self, name):
        hdr = ['t', 'v_cmd', 'w_cmd', 'x', 'y', 'theta', 'v', 'w',
               'wl', 'wr']
        if GT_TOPIC:
            hdr += ['x_gt', 'y_gt', 'th_gt', 'r_ahead']
        with open(OUT / f'{TAG}_{name}.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(hdr)
            w.writerows(self.rows)
        self.rows = []


def main():
    rclpy.init()
    n = Tester()
    deadline = time.time() + 30
    while n.odom is None and time.time() < deadline:
        rclpy.spin_once(n, timeout_sec=0.1)
    if n.odom is None:
        print('no odometry received')
        return
    n.t0 = n.now()
    # 1 step: 1.0 m/s for 4 s, then 0 for 2 s
    n.spin_for(0.5, (0.0, 0.0))
    n.spin_for(4.0, (1.0, 0.0))
    n.spin_for(2.0, (0.0, 0.0))
    n.save('step')
    # 2 arc: 0.5 m/s, 0.25 rad/s (R = 2 m) for one revolution
    n.t0 = n.now()
    n.spin_for(2 * math.pi / 0.25, (0.5, 0.25))
    n.spin_for(1.5, (0.0, 0.0))
    n.save('arc')
    # 3 time-out: 0.5 m/s for 3 s, then silence
    n.t0 = n.now()
    n.spin_for(3.0, (0.5, 0.0))
    n.spin_for(2.0, None)
    n.save('timeout')
    if GT_TOPIC:
        # 4 collision: drive slowly into the end wall and keep pushing
        n.t0 = n.now()
        n.spin_for(12.0, (0.3, 0.0))
        n.spin_for(1.0, (0.0, 0.0))
        n.save('wall')
    # transforms
    lines = []
    for parent, child in [('base_link', 'laser_front'),
                          ('base_link', 'laser_rear'),
                          ('base_link', 'camera_low_optical_frame'),
                          ('odom', 'base_link'),
                          ('odom', 'laser_front')]:
        try:
            t = n.tf.lookup_transform(parent, child, rclpy.time.Time())
            tr, q = t.transform.translation, t.transform.rotation
            lines.append(f'{parent} -> {child}: '
                         f'xyz=({tr.x:.3f}, {tr.y:.3f}, {tr.z:.3f}) '
                         f'q=({q.x:.3f}, {q.y:.3f}, {q.z:.3f}, {q.w:.3f})')
        except Exception as e:  # noqa: BLE001
            lines.append(f'{parent} -> {child}: {e}')
    (OUT / f'{TAG}_tf.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
