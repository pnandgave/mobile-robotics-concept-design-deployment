"""Compare Nav2 global planners on the running example's routes.

Run while map_server (true or SLAM map), planner_server (with the five
planners of amr_nav2_params.yaml) and a static map->odom->base_link
transform are up. Calls ComputePathToPose with use_start=True for each
route and planner, five times, and writes _out/planners_<map>.json.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import ComputePathToPose

OUT = Path(__file__).resolve().parents[1] / '_out'
TAG = sys.argv[1] if len(sys.argv) > 1 else 'true'
PLANNERS = ['NavFn', 'Smac2D', 'ThetaStar', 'SmacHybrid', 'SmacLattice']
POINTS = {'DOCK': (3.0, 10.0, 0.0), 'PICK': (40.0, 16.8, 0.0),
          'PACK': (57.0, 10.0, 0.0)}
ROUTES = [('DOCK', 'PICK'), ('PICK', 'PACK'), ('PACK', 'DOCK')]
REPEATS = 5


def pose(node, x, y, yaw):
    p = PoseStamped()
    p.header.frame_id = 'map'
    p.header.stamp = node.get_clock().now().to_msg()
    p.pose.position.x, p.pose.position.y = x, y
    p.pose.orientation.z = math.sin(yaw / 2)
    p.pose.orientation.w = math.cos(yaw / 2)
    return p


def main():
    rclpy.init()
    node = Node('planner_compare')
    client = ActionClient(node, ComputePathToPose, 'compute_path_to_pose')
    if not client.wait_for_server(timeout_sec=60.0):
        print('planner server not available')
        return
    results = []
    for a, b in ROUTES:
        for pl in PLANNERS:
            for k in range(REPEATS):
                goal = ComputePathToPose.Goal()
                goal.start = pose(node, *POINTS[a])
                goal.goal = pose(node, *POINTS[b])
                goal.planner_id = pl
                goal.use_start = True
                t0 = time.time()
                fut = client.send_goal_async(goal)
                rclpy.spin_until_future_complete(node, fut)
                h = fut.result()
                if not h.accepted:
                    results.append(dict(route=f'{a}-{b}', planner=pl,
                                        ok=False))
                    continue
                rf = h.get_result_async()
                rclpy.spin_until_future_complete(node, rf)
                wall = time.time() - t0
                res = rf.result().result
                xy = [(p.pose.position.x, p.pose.position.y)
                      for p in res.path.poses]
                d = dict(route=f'{a}-{b}', planner=pl, run=k,
                         ok=len(xy) > 1,
                         error_code=int(getattr(res, 'error_code', 0)),
                         planning_time=res.planning_time.sec
                         + res.planning_time.nanosec * 1e-9,
                         wall_time=wall, n=len(xy))
                if len(xy) > 1:
                    arr = np.array(xy)
                    d['length'] = float(np.sum(np.hypot(*np.diff(arr, axis=0).T)))
                    if k == 0:
                        d['path'] = arr[::2].round(3).tolist()
                results.append(d)
                print(a, b, pl, k, d.get('ok'), round(d.get('length', 0), 2),
                      round(d['planning_time'], 4), flush=True)
    (OUT / f'planners_{TAG}.json').write_text(json.dumps(results))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
