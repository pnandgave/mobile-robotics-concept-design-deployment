"""slam_toolbox (online, asynchronous) for the running example.

Uses slam_toolbox's own launch file, which starts the lifecycle node
and configures and activates it.
"""
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    params = PathJoinSubstitution([FindPackageShare('amr_navigation'),
                                   'config', 'slam_toolbox_params.yaml'])
    return LaunchDescription([
        IncludeLaunchDescription(
            PathJoinSubstitution([FindPackageShare('slam_toolbox'),
                                  'launch', 'online_async_launch.py']),
            launch_arguments={'slam_params_file': params,
                              'use_sim_time': 'true'}.items()),
    ])
