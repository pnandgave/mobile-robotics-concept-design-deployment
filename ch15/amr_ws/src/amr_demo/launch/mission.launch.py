"""Starts the battery, charger, docking and monitor nodes."""
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    params = str(Path(get_package_share_directory('amr_demo'))
                 / 'config' / 'mission.yaml')
    names = ['battery_node', 'charger_node', 'dock_server',
             'battery_monitor']
    return LaunchDescription([
        Node(package='amr_demo', executable=n, name=n,
             parameters=[params], output='screen')
        for n in names
    ])
