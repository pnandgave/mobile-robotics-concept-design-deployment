"""Simulated battery of the running-example AMR (Chapter 8 values).

Publishes sensor_msgs/BatteryState. A real robot would read the
battery management system instead; the interface stays the same.
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from rcl_interfaces.msg import SetParametersResult
from sensor_msgs.msg import BatteryState
from std_msgs.msg import Bool


class BatteryNode(Node):

    def __init__(self):
        super().__init__('battery_node')
        self.declare_parameter('capacity_ah', 50.0)      # Chapter 8
        self.declare_parameter('discharge_a', 4.93)      # 126.3 W / 25.6 V
        self.declare_parameter('charge_a', 25.0)         # assumed, 0.5C
        self.declare_parameter('initial_soc', 0.80)
        self.declare_parameter('rate_hz', 1.0)
        self.declare_parameter('time_scale', 1.0)        # sim s per s
        self.add_on_set_parameters_callback(self.check_params)
        self.soc = self.get_parameter('initial_soc').value
        self.charging = False
        self.pub = self.create_publisher(BatteryState, 'battery_state', 10)
        latched = QoSProfile(depth=1,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Bool, 'charging', self.on_charging,
                                 latched)
        period = 1.0 / self.get_parameter('rate_hz').value
        self.timer = self.create_timer(period, self.tick)

    def check_params(self, params):
        for p in params:
            if p.name in ('capacity_ah', 'rate_hz', 'time_scale') \
                    and p.value <= 0.0:
                return SetParametersResult(
                    successful=False, reason=f'{p.name} must be > 0')
            if p.name in ('discharge_a', 'charge_a') and p.value < 0.0:
                return SetParametersResult(
                    successful=False, reason=f'{p.name} must be >= 0')
        return SetParametersResult(successful=True)

    def on_charging(self, msg):
        if msg.data != self.charging:
            self.get_logger().info(f'charging = {msg.data}')
        self.charging = msg.data

    def tick(self):
        cap = self.get_parameter('capacity_ah').value
        dt_h = (self.get_parameter('time_scale').value
                / self.get_parameter('rate_hz').value / 3600.0)
        if self.charging:
            current = self.get_parameter('charge_a').value
        else:
            current = -self.get_parameter('discharge_a').value
        self.soc = min(1.0, max(0.0, self.soc + current * dt_h / cap))
        msg = BatteryState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.voltage = 25.6                 # nominal; real value from BMS
        msg.current = current              # negative when discharging
        msg.charge = self.soc * cap
        msg.capacity = cap
        msg.design_capacity = 50.0
        msg.percentage = self.soc          # 0..1 in sensor_msgs
        msg.power_supply_status = (
            BatteryState.POWER_SUPPLY_STATUS_CHARGING if self.charging
            else BatteryState.POWER_SUPPLY_STATUS_DISCHARGING)
        msg.power_supply_technology = \
            BatteryState.POWER_SUPPLY_TECHNOLOGY_LIFE
        msg.present = True
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = BatteryNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
