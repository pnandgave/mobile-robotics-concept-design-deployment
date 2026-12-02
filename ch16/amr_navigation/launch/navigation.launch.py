"""Nav2 for the running example: localisation (map server + AMCL)
and navigation servers, each group under its own lifecycle manager.

Arguments: map:=<yaml> (empty to skip localisation, e.g. with SLAM),
params_file:=<yaml>, use_sim_time:=true|false.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction
from launch.conditions import IfCondition
from launch.substitutions import (LaunchConfiguration, PathJoinSubstitution,
                                  PythonExpression)
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

NAV_NODES = [
    ('nav2_controller', 'controller_server', [('cmd_vel', 'cmd_vel_nav')]),
    ('nav2_smoother', 'smoother_server', []),
    ('nav2_planner', 'planner_server', []),
    ('nav2_behaviors', 'behavior_server', [('cmd_vel', 'cmd_vel_nav')]),
    ('nav2_velocity_smoother', 'velocity_smoother',
     [('cmd_vel', 'cmd_vel_nav')]),
    ('nav2_collision_monitor', 'collision_monitor', []),
    ('nav2_bt_navigator', 'bt_navigator', []),
    ('nav2_waypoint_follower', 'waypoint_follower', []),
]


def generate_launch_description():
    params = LaunchConfiguration('params_file')
    map_yaml = LaunchConfiguration('map')
    sim = {'use_sim_time': LaunchConfiguration('use_sim_time')}
    have_map = PythonExpression(["'", map_yaml, "' != ''"])

    localisation = GroupAction(condition=IfCondition(have_map), actions=[
        Node(package='nav2_map_server', executable='map_server',
             name='map_server', output='screen',
             parameters=[params, sim, {'yaml_filename': map_yaml}]),
        Node(package='nav2_amcl', executable='amcl', name='amcl',
             output='screen', parameters=[params, sim]),
        Node(package='nav2_lifecycle_manager',
             executable='lifecycle_manager',
             name='lifecycle_manager_localization',
             parameters=[sim, {'autostart': True,
                               'node_names': ['map_server', 'amcl']}]),
    ])
    navigation = [
        Node(package=pkg, executable=exe, name=exe, output='screen',
             parameters=[params, sim], remappings=remap)
        for pkg, exe, remap in NAV_NODES
    ] + [
        Node(package='nav2_lifecycle_manager',
             executable='lifecycle_manager',
             name='lifecycle_manager_navigation',
             parameters=[sim, {'autostart': True,
                               'node_names': [n[1] for n in NAV_NODES]}]),
    ]
    return LaunchDescription([
        DeclareLaunchArgument('map', default_value=''),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('params_file', default_value=PathJoinSubstitution(
            [FindPackageShare('amr_navigation'), 'config',
             'amr_nav2_params.yaml'])),
        localisation,
    ] + navigation)
