import rclpy
from rclpy.node import Node
from sensor_msgs.msg import BatteryState


class Battery(Node):
    """Publishes the state of charge of a 50 Ah battery."""

    def __init__(self):
        super().__init__('battery')
        self.declare_parameter('current_a', 4.93)    # mean draw, A
        self.soc = 0.80
        self.pub = self.create_publisher(BatteryState,
                                         'battery_state', 10)
        self.create_timer(0.1, self.tick)            # 10 Hz

    def tick(self):
        i = self.get_parameter('current_a').value
        self.soc -= i * (60 / 3600) / 50.0    # one minute per tick
        msg = BatteryState(percentage=self.soc, current=-i)
        msg.header.stamp = self.get_clock().now().to_msg()
        self.pub.publish(msg)


class Monitor(Node):
    """Keeps the states of charge it receives."""

    def __init__(self):
        super().__init__('monitor')
        self.soc = []
        self.create_subscription(BatteryState, 'battery_state',
                                 self.on_msg, 10)

    def on_msg(self, msg):
        self.soc.append(msg.percentage)


rclpy.init()
battery, monitor = Battery(), Monitor()
executor = rclpy.executors.SingleThreadedExecutor()
executor.add_node(battery)
executor.add_node(monitor)
while len(monitor.soc) < 3:
    executor.spin_once(timeout_sec=1.0)
print([round(s, 4) for s in monitor.soc])
rclpy.shutdown()
# prints: [0.7984, 0.7967, 0.7951]
