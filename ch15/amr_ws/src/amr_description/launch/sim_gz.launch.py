"""Running-example AMR in Gazebo Harmonic with ros2_control.

Usage: ros2 launch amr_description sim_gz.launch.py headless:=true
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.substitutions import (Command, LaunchConfiguration,
                                  PathJoinSubstitution, PythonExpression)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare('amr_description')
    world = PathJoinSubstitution([pkg, 'worlds', 'aisle.sdf'])
    xacro_file = PathJoinSubstitution([pkg, 'urdf', 'amr.urdf.xacro'])
    description = ParameterValue(
        Command(['xacro ', xacro_file, ' sim_mode:=gz']), value_type=str)
    headless = LaunchConfiguration('headless')
    gz_args = PythonExpression([
        "'-r -s --headless-rendering ' if '", headless,
        "' == 'true' else '-r '"])

    gazebo = IncludeLaunchDescription(
        PathJoinSubstitution(
            [FindPackageShare('ros_gz_sim'), 'launch', 'gz_sim.launch.py']),
        launch_arguments={'gz_args': [gz_args, world],
                          'on_exit_shutdown': 'true'}.items())

    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false'),
        gazebo,
        Node(package='robot_state_publisher',
             executable='robot_state_publisher',
             parameters=[{'robot_description': description,
                          'use_sim_time': True}]),
        Node(package='ros_gz_sim', executable='create',
             arguments=['-topic', 'robot_description', '-name', 'amr',
                        '-z', '0.01']),
        Node(package='ros_gz_bridge', executable='parameter_bridge',
             arguments=[
                 '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
                 '/laser_front/scan@sensor_msgs/msg/LaserScan'
                 '[gz.msgs.LaserScan',
                 '/laser_rear/scan@sensor_msgs/msg/LaserScan'
                 '[gz.msgs.LaserScan',
                 '/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
                 '/ground_truth@nav_msgs/msg/Odometry[gz.msgs.Odometry'],
             parameters=[{'use_sim_time': True}]),
        Node(package='controller_manager', executable='spawner',
             arguments=['joint_state_broadcaster',
                        '--switch-timeout', '60'],
             parameters=[{'use_sim_time': True}]),
        Node(package='controller_manager', executable='spawner',
             arguments=['diff_drive_controller',
                        '--switch-timeout', '60'],
             parameters=[{'use_sim_time': True}]),
    ])
