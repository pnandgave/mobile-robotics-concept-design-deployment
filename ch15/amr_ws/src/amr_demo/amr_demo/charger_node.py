"""Charger interface: a service to switch charging on and off.

The charging state is published with transient-local durability, so a
node that starts later still receives the last state.
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from std_msgs.msg import Bool
from std_srvs.srv import SetBool


class ChargerNode(Node):

    def __init__(self):
        super().__init__('charger_node')
        latched = QoSProfile(depth=1,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(Bool, 'charging', latched)
        self.srv = self.create_service(SetBool, 'charger/enable',
                                       self.on_enable)
        self.pub.publish(Bool(data=False))

    def on_enable(self, request, response):
        self.pub.publish(Bool(data=request.data))
        response.success = True
        response.message = 'charging on' if request.data else 'charging off'
        self.get_logger().info(response.message)
        return response


def main():
    rclpy.init()
    node = ChargerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
