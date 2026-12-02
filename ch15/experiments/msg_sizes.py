"""Serialised (CDR) sizes of common messages, for link budgets."""
from rclpy.serialization import serialize_message
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import BatteryState, Imu, JointState, LaserScan

js = JointState(name=['left_wheel_joint', 'right_wheel_joint'],
                position=[0.0, 0.0], velocity=[0.0, 0.0])
js.header.frame_id = ''
imu = Imu()
imu.header.frame_id = 'imu_link'
odom = Odometry()
odom.header.frame_id, odom.child_frame_id = 'odom', 'base_link'
tw = TwistStamped()
tw.header.frame_id = 'base_link'
scan = LaserScan(ranges=[0.0] * 1619)
scan.header.frame_id = 'laser_front'
bat = BatteryState()
for name, m in [('TwistStamped', tw), ('JointState (2 wheels)', js),
                ('Imu', imu), ('Odometry', odom), ('BatteryState', bat),
                ('LaserScan (1619 beams)', scan)]:
    print(f'{name:24s} {len(serialize_message(m)):6d} bytes')
