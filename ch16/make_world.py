"""Write the running example's 60 m x 20 m warehouse (Chapter 13 map) as an SDF world.

Racks, pillars and packing stations are solid boxes 2.0 m high; the
outer walls have their inner faces at x = 0, 60 m and y = 0, 20 m.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'ch13'))
from plan_lib import warehouse  # noqa: E402

_, rects = warehouse()
H = 2.0
walls = [(-0.2, -0.2, 60.2, 0.0), (-0.2, 20.0, 60.2, 20.2),
         (-0.2, 0.0, 0.0, 20.0), (60.0, 0.0, 60.2, 20.0)]


def box(name, x0, y0, x1, y1):
    cx, cy, sx, sy = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    g = f'<geometry><box><size>{sx:.3f} {sy:.3f} {H}</size></box></geometry>'
    return f'''    <model name="{name}"><static>true</static>
      <pose>{cx:.3f} {cy:.3f} {H / 2} 0 0 0</pose>
      <link name="link"><collision name="c">{g}</collision>
        <visual name="v">{g}</visual></link></model>
'''


out = ['''<?xml version="1.0"?>
<sdf version="1.9">
  <world name="warehouse">
    <physics name="1ms" type="ode">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <light type="directional" name="sun">
      <pose>30 10 20 0 0 0</pose><direction>-0.5 0.1 -0.9</direction>
    </light>
    <model name="floor"><static>true</static>
      <link name="link">
        <collision name="c"><geometry><plane><normal>0 0 1</normal><size>80 40</size></plane></geometry></collision>
        <visual name="v"><geometry><plane><normal>0 0 1</normal><size>80 40</size></plane></geometry></visual>
      </link></model>
''']
for i, r in enumerate(walls):
    out.append(box(f'wall_{i}', *r))
for i, r in enumerate(rects):
    out.append(box(f'obj_{i}', *r))
out.append('  </world>\n</sdf>\n')
dst = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'warehouse.sdf')
open(dst, 'w').write(''.join(out))
print('wrote', dst, len(rects), 'objects')
