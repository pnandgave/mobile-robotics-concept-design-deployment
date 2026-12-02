"""Which publisher/subscription QoS pairs exchange messages?

For each pair, a publisher and a subscription are created in one
process, allowed to match, and five messages are sent. A second test
creates the subscription only after the publisher has sent its last
message (a late joiner).
"""
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSProfile, ReliabilityPolicy as Rel,
                       DurabilityPolicy as Dur, qos_profile_sensor_data)
from rclpy.event_handler import SubscriptionEventCallbacks
from std_msgs.msg import Int32


def run(node, pub_qos, sub_qos, late=False):
    topic = f'qos_{run.k}'
    run.k += 1
    got, incompatible = [], []
    pub = node.create_publisher(Int32, topic, pub_qos)
    ev = SubscriptionEventCallbacks(
        incompatible_qos=lambda e: incompatible.append(e))

    def make_sub():
        return node.create_subscription(
            Int32, topic, lambda m: got.append(m.data), sub_qos,
            event_callbacks=ev)

    sub = None if late else make_sub()
    spin(node, 1.0)
    for i in range(5):
        pub.publish(Int32(data=i))
        spin(node, 0.05)
    if late:
        sub = make_sub()
    spin(node, 1.0)
    node.destroy_subscription(sub)
    node.destroy_publisher(pub)
    return len(got), bool(incompatible)


run.k = 0


def spin(node, dt):
    end = time.time() + dt
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.01)


def q(rel, dur=Dur.VOLATILE, depth=10):
    return QoSProfile(depth=depth, reliability=rel, durability=dur)


def main():
    rclpy.init()
    node = Node('qos_check')
    lines = ['test | publisher | subscription | received of 5 | '
             'incompatible event']
    pairs = [
        ('reliable', q(Rel.RELIABLE), 'reliable', q(Rel.RELIABLE)),
        ('reliable', q(Rel.RELIABLE), 'best effort', q(Rel.BEST_EFFORT)),
        ('best effort', q(Rel.BEST_EFFORT), 'best effort',
         q(Rel.BEST_EFFORT)),
        ('best effort', q(Rel.BEST_EFFORT), 'reliable', q(Rel.RELIABLE)),
        ('sensor data', qos_profile_sensor_data, 'default (reliable)',
         q(Rel.RELIABLE)),
        ('default (reliable)', q(Rel.RELIABLE), 'sensor data',
         qos_profile_sensor_data),
        ('volatile', q(Rel.RELIABLE), 'transient local',
         q(Rel.RELIABLE, Dur.TRANSIENT_LOCAL)),
    ]
    for pn, pq, sn, sq in pairs:
        n, inc = run(node, pq, sq)
        lines.append(f'matched | {pn} | {sn} | {n} | {inc}')
    late = [
        ('transient local, depth 1',
         q(Rel.RELIABLE, Dur.TRANSIENT_LOCAL, 1),
         'transient local', q(Rel.RELIABLE, Dur.TRANSIENT_LOCAL)),
        ('transient local, depth 10',
         q(Rel.RELIABLE, Dur.TRANSIENT_LOCAL, 10),
         'transient local', q(Rel.RELIABLE, Dur.TRANSIENT_LOCAL)),
        ('transient local, depth 1',
         q(Rel.RELIABLE, Dur.TRANSIENT_LOCAL, 1),
         'volatile', q(Rel.RELIABLE)),
        ('volatile', q(Rel.RELIABLE), 'volatile', q(Rel.RELIABLE)),
    ]
    for pn, pq, sn, sq in late:
        n, inc = run(node, pq, sq, late=True)
        lines.append(f'late joiner | {pn} | {sn} | {n} | {inc}')
    print('\n'.join(lines))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
