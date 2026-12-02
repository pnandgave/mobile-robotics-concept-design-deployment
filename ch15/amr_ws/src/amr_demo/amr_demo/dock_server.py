"""Docking action server (simulated final approach, Chapter 14).

Drives the last metre towards the charger at a slow speed, sends the
remaining distance as feedback, and switches the charger on through
its service when contact is made. The goal can be cancelled.
"""
import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from std_srvs.srv import SetBool
from amr_interfaces.action import Dock


class DockServer(Node):

    def __init__(self):
        super().__init__('dock_server')
        self.declare_parameter('approach_distance', 1.0)   # m
        self.declare_parameter('approach_speed', 0.1)      # m/s
        self.declare_parameter('feedback_hz', 10.0)
        self.declare_parameter('known_docks', ['dock_1'])
        group = ReentrantCallbackGroup()
        self.charger = self.create_client(SetBool, 'charger/enable',
                                          callback_group=group)
        self.server = ActionServer(
            self, Dock, 'dock', self.execute,
            goal_callback=self.on_goal,
            cancel_callback=lambda goal: CancelResponse.ACCEPT,
            callback_group=group)

    def on_goal(self, goal):
        docks = self.get_parameter('known_docks').value
        if goal.dock_id not in docks:
            self.get_logger().warn(f'unknown dock {goal.dock_id}')
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def execute(self, handle):
        dist = self.get_parameter('approach_distance').value
        speed = self.get_parameter('approach_speed').value
        hz = self.get_parameter('feedback_hz').value
        rate = self.create_rate(hz)
        fb = Dock.Feedback()
        self.get_logger().info(f'docking at {handle.request.dock_id}')
        while dist > 0.0:
            if handle.is_cancel_requested:
                handle.canceled()
                self.get_logger().info('docking cancelled')
                return Dock.Result(success=False)
            dist = max(0.0, dist - speed / hz)
            fb.distance_remaining = dist
            handle.publish_feedback(fb)
            rate.sleep()
        ok = self.switch_charger(True)
        handle.succeed() if ok else handle.abort()
        self.destroy_rate(rate)
        return Dock.Result(success=ok, lateral_error=0.0)

    def switch_charger(self, on):
        if not self.charger.wait_for_service(timeout_sec=2.0):
            self.get_logger().error('charger service not available')
            return False
        future = self.charger.call_async(SetBool.Request(data=on))
        rate = self.create_rate(100.0)
        while rclpy.ok() and not future.done():
            rate.sleep()
        self.destroy_rate(rate)
        return future.result() is not None and future.result().success


def main():
    rclpy.init()
    node = DockServer()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
