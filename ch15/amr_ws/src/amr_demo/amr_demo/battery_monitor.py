"""Sends the robot to its charger when the state of charge is low."""
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from sensor_msgs.msg import BatteryState
from amr_interfaces.action import Dock


class BatteryMonitor(Node):

    def __init__(self):
        super().__init__('battery_monitor')
        self.declare_parameter('low_soc', 0.25)
        self.declare_parameter('dock_id', 'dock_1')
        self.client = ActionClient(self, Dock, 'dock')
        self.create_subscription(BatteryState, 'battery_state',
                                 self.on_battery, 10)
        self.busy = False
        self.last_tenth = None

    def on_battery(self, msg):
        tenth = round(msg.percentage, 3)
        if tenth != self.last_tenth:
            self.get_logger().info(f'soc {msg.percentage:.3f}')
            self.last_tenth = tenth
        low = self.get_parameter('low_soc').value
        charging = (msg.power_supply_status
                    == BatteryState.POWER_SUPPLY_STATUS_CHARGING)
        if msg.percentage < low and not self.busy and not charging:
            self.send_dock_goal()

    def send_dock_goal(self):
        if not self.client.wait_for_server(timeout_sec=1.0):
            self.get_logger().warn('dock action server not available')
            return
        self.busy = True
        goal = Dock.Goal(dock_id=self.get_parameter('dock_id').value)
        self.get_logger().info(f'low battery: docking at {goal.dock_id}')
        future = self.client.send_goal_async(
            goal, feedback_callback=self.on_feedback)
        future.add_done_callback(self.on_goal_response)

    def on_feedback(self, msg):
        d = msg.feedback.distance_remaining
        if abs(d * 10 - round(d * 10)) < 1e-6:     # every 0.1 m
            self.get_logger().info(f'distance remaining {d:.1f} m')

    def on_goal_response(self, future):
        handle = future.result()
        if not handle.accepted:
            self.get_logger().error('dock goal rejected')
            self.busy = False
            return
        handle.get_result_async().add_done_callback(self.on_result)

    def on_result(self, future):
        result = future.result().result
        self.get_logger().info(f'docked: success={result.success}')
        self.busy = False


def main():
    rclpy.init()
    node = BatteryMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
