"""Running-example AMR in the 60 m x 20 m warehouse (Gazebo Harmonic).

The robot starts at the dock, (3.0, 10.0) m, facing +x.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.substitutions import (Command, LaunchConfiguration,
                                  PathJoinSubstitution)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    desc = FindPackageShare('amr_description')
    world = PathJoinSubstitution(
        [FindPackageShare('amr_navigation'), 'worlds', 'warehouse.sdf'])
    xacro_file = PathJoinSubstitution([desc, 'urdf', 'amr.urdf.xacro'])
    description = ParameterValue(
        Command(['xacro ', xacro_file, ' sim_mode:=gz']), value_type=str)
    x, y, yaw = (LaunchConfiguration(n) for n in ('x', 'y', 'yaw'))
    sim = {'use_sim_time': True}
    gazebo = IncludeLaunchDescription(
        PathJoinSubstitution(
            [FindPackageShare('ros_gz_sim'), 'launch', 'gz_sim.launch.py']),
        launch_arguments={'gz_args': ['-r -s --headless-rendering ', world],
                          'on_exit_shutdown': 'true'}.items())
    return LaunchDescription([
        DeclareLaunchArgument('x', default_value='3.0'),
        DeclareLaunchArgument('y', default_value='10.0'),
        DeclareLaunchArgument('yaw', default_value='0.0'),
        gazebo,
        Node(package='robot_state_publisher',
             executable='robot_state_publisher',
             parameters=[{'robot_description': description}, sim]),
        Node(package='ros_gz_sim', executable='create',
             arguments=['-topic', 'robot_description', '-name', 'amr',
                        '-x', x, '-y', y, '-z', '0.01', '-Y', yaw]),
        Node(package='ros_gz_bridge', executable='parameter_bridge',
             arguments=[
                 '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
                 '/laser_front/scan@sensor_msgs/msg/LaserScan'
                 '[gz.msgs.LaserScan',
                 '/laser_rear/scan@sensor_msgs/msg/LaserScan'
                 '[gz.msgs.LaserScan',
                 '/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
                 '/ground_truth@nav_msgs/msg/Odometry[gz.msgs.Odometry'],
             parameters=[sim]),
        Node(package='controller_manager', executable='spawner',
             arguments=['joint_state_broadcaster', '--switch-timeout', '60'],
             parameters=[sim]),
        Node(package='controller_manager', executable='spawner',
             arguments=['diff_drive_controller', '--switch-timeout', '60'],
             parameters=[sim]),
    ])
