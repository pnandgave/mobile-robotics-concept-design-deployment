"""Example 15.6: a scanner point in the map frame, by hand and by tf2.

The transforms are inserted into a tf2 buffer directly, so no running
ROS graph is needed.
"""
import math
import numpy as np
import rclpy.time
from geometry_msgs.msg import PointStamped, TransformStamped
from tf2_ros import Buffer
import tf2_geometry_msgs  # noqa: F401  registers PointStamped


def tfm(parent, child, x, y, z, yaw_deg):
    t = TransformStamped()
    t.header.frame_id, t.child_frame_id = parent, child
    t.transform.translation.x, t.transform.translation.y = x, y
    t.transform.translation.z = z
    h = math.radians(yaw_deg) / 2
    t.transform.rotation.z, t.transform.rotation.w = math.sin(h), math.cos(h)
    return t


def H(x, y, yaw_deg):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return np.array([[c, -s, x], [s, c, y], [0, 0, 1.0]])


MAP_ODOM = (0.20, -0.15, 1.5)        # from localisation
ODOM_BASE = (12.40, 3.10, 10.0)      # from wheel odometry
BASE_LASER = (0.45, 0.0, 0.0)        # from the URDF (z = 0.15 m)
r, beam = 2.00, 30.0                 # range (m), beam angle (deg)

# by hand, 2D homogeneous transforms (Eqs. 15.1, 15.2)
p_laser = np.array([r * math.cos(math.radians(beam)),
                    r * math.sin(math.radians(beam)), 1.0])
T = H(*MAP_ODOM) @ H(*ODOM_BASE) @ H(*BASE_LASER)
p_map = T @ p_laser
print('point in laser frame', p_laser[:2].round(4))
print('map->base_link', (H(*MAP_ODOM) @ H(*ODOM_BASE))[:2, 2].round(4),
      round(MAP_ODOM[2] + ODOM_BASE[2], 2))
print('by hand: point in map', p_map[:2].round(4))

# with tf2
buf = Buffer()
buf.set_transform_static(tfm('map', 'odom', *MAP_ODOM[:2], 0, MAP_ODOM[2]),
                         'example')
buf.set_transform_static(tfm('odom', 'base_link', *ODOM_BASE[:2], 0,
                             ODOM_BASE[2]), 'example')
buf.set_transform_static(tfm('base_link', 'laser_front', 0.45, 0.0, 0.15,
                             0.0), 'example')
pt = PointStamped()
pt.header.frame_id = 'laser_front'
pt.point.x, pt.point.y = p_laser[0], p_laser[1]
out = buf.transform(pt, 'map')
print('tf2:     point in map', round(out.point.x, 4), round(out.point.y, 4),
      round(out.point.z, 4))

# Eq. 15.3: correction published by localisation
MAP_BASE_EST = H(*MAP_ODOM) @ H(*ODOM_BASE)
M = MAP_BASE_EST @ np.linalg.inv(H(*ODOM_BASE))
print('map->odom recovered', M[:2, 2].round(4),
      round(math.degrees(math.atan2(M[1, 0], M[0, 0])), 3))
