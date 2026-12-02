"""Robot model, ros2_control with mock hardware, and the controllers."""
from launch import LaunchDescription
from launch.substitutions import Command, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare('amr_description')
    xacro_file = PathJoinSubstitution([pkg, 'urdf', 'amr.urdf.xacro'])
    controllers = PathJoinSubstitution(
        [pkg, 'config', 'amr_controllers.yaml'])
    description = ParameterValue(
        Command(['xacro ', xacro_file, ' sim_mode:=mock']), value_type=str)

    return LaunchDescription([
        Node(package='robot_state_publisher',
             executable='robot_state_publisher',
             parameters=[{'robot_description': description}]),
        Node(package='controller_manager', executable='ros2_control_node',
             parameters=[controllers],
             remappings=[('~/robot_description', '/robot_description')],
             output='screen'),
        Node(package='controller_manager', executable='spawner',
             arguments=['joint_state_broadcaster']),
        Node(package='controller_manager', executable='spawner',
             arguments=['diff_drive_controller']),
    ])
