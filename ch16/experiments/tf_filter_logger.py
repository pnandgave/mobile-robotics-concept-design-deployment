"""Replay helper for offline SLAM on a recorded bag.

Republishes /tf_bag on /tf without transforms whose parent is 'map'
(those came from the SLAM that ran during recording), and logs the new
SLAM's map -> base_link estimate with the ground truth at 10 Hz.
usage: tf_filter_logger.py <tag> --ros-args -p use_sim_time:=true
"""
import csv
import math
import sys
from pathlib import Path

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformListener

OUT = Path(__file__).resolve().parents[1] / '_out'
TAG = [a for a in sys.argv[1:] if not a.startswith('-')][0]


def yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y),
                      1 - 2 * (q.y * q.y + q.z * q.z))


class Filt(Node):

    def __init__(self):
        super().__init__('tf_filter_logger')
        self.pub = self.create_publisher(TFMessage, '/tf', 100)
        self.create_subscription(TFMessage, '/tf_bag', self.on_tf, 100)
        self.create_subscription(Odometry, '/ground_truth', self.on_gt, 20)
        self.buf = Buffer()
        TransformListener(self.buf, self)
        self.gt = None
        self.rows = []
        self.create_timer(0.1, self.log)

    def on_tf(self, m):
        keep = [t for t in m.transforms if t.header.frame_id != 'map']
        if keep:
            self.pub.publish(TFMessage(transforms=keep))

    def on_gt(self, m):
        p = m.pose.pose
        self.gt = (p.position.x, p.position.y, yaw(p.orientation))

    def log(self):
        if self.gt is None:
            return
        try:
            t = self.buf.lookup_transform('map', 'base_link',
                                          rclpy.time.Time())
        except Exception:  # noqa: BLE001
            return
        self.rows.append([self.get_clock().now().nanoseconds * 1e-9,
                          *self.gt, t.transform.translation.x,
                          t.transform.translation.y,
                          yaw(t.transform.rotation)])


def main():
    rclpy.init()
    n = Filt()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    with open(OUT / f'{TAG}_poses.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t', 'x_gt', 'y_gt', 'th_gt', 'x_slam', 'y_slam',
                    'th_slam'])
        w.writerows(n.rows)
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
