"""Drive the running example's mission with Nav2 and log the result.

DOCK -> PICK -> PACK -> DOCK with NavigateToPose. The controller and
planner are chosen through the behaviour tree's selector topics.
usage: nav_run.py <tag> <controller> <planner> [x0 y0 yaw0_deg]
       --ros-args -p use_sim_time:=true
The optional pose is published as the initial pose for AMCL (to test
a wrong initial estimate); otherwise AMCL starts at the dock.
Environment: NAV_LEGS (number of legs, default 3) and NAV_TIMEOUT
(simulated seconds per leg, default 400) shorten the wrong-pose tests.
Writes _out/nav_<tag>.csv (10 Hz log) and _out/nav_<tag>.json.
"""
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from geometry_msgs.msg import (PoseStamped, PoseWithCovarianceStamped,
                               TwistStamped)
from nav_msgs.msg import Odometry
from nav2_msgs.action import NavigateToPose
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

OUT = Path(__file__).resolve().parents[1] / '_out'
args = [a for a in sys.argv[1:] if not a.startswith('--')][:6]
TAG, CTRL, PLAN = args[0], args[1], args[2]
INIT = tuple(float(a) for a in args[3:6]) if len(args) >= 6 else None
GOALS = [('PICK', 40.0, 16.8, 0.0), ('PACK', 57.0, 10.0, 0.0),
         ('DOCK', 3.0, 10.0, 0.0)]
GOALS = GOALS[:int(os.environ.get('NAV_LEGS', '3'))]
TIMEOUT = float(os.environ.get('NAV_TIMEOUT', '400'))


def yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y),
                      1 - 2 * (q.y * q.y + q.z * q.z))


class Runner(Node):

    def __init__(self):
        super().__init__('nav_runner')
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.sel_c = self.create_publisher(String, 'controller_selector',
                                           latched)
        self.sel_p = self.create_publisher(String, 'planner_selector',
                                           latched)
        self.init_pub = self.create_publisher(PoseWithCovarianceStamped,
                                              'initialpose', 10)
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.create_subscription(Odometry, '/ground_truth', self.on_gt, 20)
        self.create_subscription(TwistStamped,
                                 '/diff_drive_controller/cmd_vel',
                                 self.on_cmd, 20)
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.gt = None
        self.cmd = (0.0, 0.0)
        self.rows = []
        self.leg = ''
        self.recoveries = 0
        self.create_timer(0.1, self.log)

    def on_gt(self, m):
        p = m.pose.pose
        tw = m.twist.twist
        self.gt = (p.position.x, p.position.y, yaw(p.orientation),
                   tw.linear.x, tw.angular.z)

    def on_cmd(self, m):
        self.cmd = (m.twist.linear.x, m.twist.angular.z)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def log(self):
        if self.gt is None:
            return
        row = [self.now(), self.leg, *self.gt, *self.cmd]
        try:
            t = self.tf.lookup_transform('map', 'base_link',
                                         rclpy.time.Time())
            row += [t.transform.translation.x, t.transform.translation.y,
                    yaw(t.transform.rotation)]
        except Exception:  # noqa: BLE001
            row += [math.nan] * 3
        self.rows.append(row)

    def spin_for(self, dt):
        end = time.time() + dt
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def initial_pose(self, x, y, th):
        m = PoseWithCovarianceStamped()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.pose.position.x, m.pose.pose.position.y = x, y
        m.pose.pose.orientation.z = math.sin(th / 2)
        m.pose.pose.orientation.w = math.cos(th / 2)
        m.pose.covariance[0] = m.pose.covariance[7] = 0.25
        m.pose.covariance[35] = 0.07
        self.init_pub.publish(m)

    def go(self, name, x, y, th):
        self.leg = name
        g = NavigateToPose.Goal()
        g.pose = PoseStamped()
        g.pose.header.frame_id = 'map'
        g.pose.header.stamp = self.get_clock().now().to_msg()
        g.pose.pose.position.x, g.pose.pose.position.y = x, y
        g.pose.pose.orientation.z = math.sin(th / 2)
        g.pose.pose.orientation.w = math.cos(th / 2)
        rec = {'n': 0}

        def fb(msg):
            rec['n'] = max(rec['n'], msg.feedback.number_of_recoveries)
        t0 = self.now()
        fut = self.nav.send_goal_async(g, feedback_callback=fb)
        while not fut.done():
            rclpy.spin_once(self, timeout_sec=0.05)
        h = fut.result()
        if not h.accepted:
            return dict(leg=name, accepted=False)
        rf = h.get_result_async()
        while not rf.done():
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.now() - t0 > TIMEOUT:          # simulated seconds
                h.cancel_goal_async()
                self.spin_for(2.0)
                return dict(leg=name, accepted=True, status='timeout',
                            time=self.now() - t0, recoveries=rec['n'])
        res = rf.result()
        gx, gy, gth = self.gt[:3]
        return dict(leg=name, accepted=True, status=int(res.status),
                    error_code=int(getattr(res.result, 'error_code', 0)),
                    time=self.now() - t0, recoveries=rec['n'],
                    final_error=math.hypot(gx - x, gy - y),
                    final_yaw_error=math.degrees(abs(math.atan2(
                        math.sin(gth - th), math.cos(gth - th)))))


def main():
    rclpy.init()
    n = Runner()
    n.sel_c.publish(String(data=CTRL))
    n.sel_p.publish(String(data=PLAN))
    if not n.nav.wait_for_server(timeout_sec=120.0):
        print('navigate_to_pose not available')
        return
    n.spin_for(3.0)
    if INIT:
        n.initial_pose(INIT[0], INIT[1], math.radians(INIT[2]))
        n.spin_for(3.0)
    legs = []
    for name, x, y, th in GOALS:
        r = n.go(name, x, y, th)
        print(r, flush=True)
        legs.append(r)
        n.spin_for(2.0)
    hdr = ['t', 'leg', 'x_gt', 'y_gt', 'th_gt', 'v_gt', 'w_gt', 'v_cmd',
           'w_cmd', 'x_est', 'y_est', 'th_est']
    with open(OUT / f'nav_{TAG}.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(n.rows)
    (OUT / f'nav_{TAG}.json').write_text(json.dumps(
        dict(tag=TAG, controller=CTRL, planner=PLAN, init=INIT, legs=legs),
        indent=1))
    rclpy.shutdown()


if __name__ == '__main__':
    main()
