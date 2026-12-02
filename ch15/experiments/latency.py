"""Publish-to-receive latency of rclpy messages on one computer.

usage: latency.py pub|sub|both KIND N RATE OUTFILE
KIND: twist (TwistStamped), scan (LaserScan, 1619 beams), image
(Image, 640 x 480 rgb8). 'both' runs publisher and subscriber in one
process and one executor. Latency = receive time - header stamp.
"""
import json
import sys
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped
from sensor_msgs.msg import Image, LaserScan

MODE, KIND, N, RATE, OUT = (sys.argv[1], sys.argv[2], int(sys.argv[3]),
                            float(sys.argv[4]), sys.argv[5])


def make(kind):
    if kind == 'twist':
        return TwistStamped, TwistStamped()
    if kind == 'scan':
        m = LaserScan()
        m.ranges = [1.0] * 1619
        return LaserScan, m
    m = Image()
    m.height, m.width, m.encoding, m.step = 480, 640, 'rgb8', 1920
    m.data = bytes(480 * 1920)
    return Image, m


class Pub(Node):

    def __init__(self):
        super().__init__('lat_pub')
        typ, self.msg = make(KIND)
        self.pub = self.create_publisher(typ, 'lat', 10)
        self.sent = 0
        self.timer = self.create_timer(1.0 / RATE, self.tick)

    def tick(self):
        if self.sent >= N + 60:
            return
        self.msg.header.stamp = self.get_clock().now().to_msg()
        self.pub.publish(self.msg)
        self.sent += 1


class Sub(Node):

    def __init__(self):
        super().__init__('lat_sub')
        typ, _ = make(KIND)
        self.lat = []
        self.create_subscription(typ, 'lat', self.cb, 10)

    def cb(self, m):
        now = self.get_clock().now().nanoseconds
        s = m.header.stamp
        self.lat.append((now - (s.sec * 10**9 + s.nanosec)) * 1e-6)


def main():
    rclpy.init()
    nodes = []
    if MODE in ('pub', 'both'):
        nodes.append(Pub())
    if MODE in ('sub', 'both'):
        sub = Sub()
        nodes.append(sub)
    ex = rclpy.executors.SingleThreadedExecutor()
    for n in nodes:
        ex.add_node(n)
    t_end = time.time() + (N + 40) / RATE + 15
    try:
        while time.time() < t_end:
            ex.spin_once(timeout_sec=0.01)
            if MODE != 'pub' and len(sub.lat) >= N + 10:
                break
    except (KeyboardInterrupt, ExternalShutdownException):
        return
    if MODE != 'pub':
        lat = np.array(sub.lat[10:N + 10])      # drop the first 10
        res = {'kind': KIND, 'mode': MODE, 'n': int(lat.size)}
        if lat.size:
            res.update(median=float(np.median(lat)),
                       p95=float(np.percentile(lat, 95)),
                       p99=float(np.percentile(lat, 99)),
                       max=float(lat.max()))
        with open(OUT, 'w') as f:
            json.dump(res, f)
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
