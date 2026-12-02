# Chapter 16 experiments

Built and run with ROS 2 Jazzy (Nav2 1.3.13, slam_toolbox 2.8.5,
cartographer_ros 2.0.9003, Gazebo Harmonic). Build a workspace with
amr_interfaces, amr_demo and amr_description from ch15/amr_ws/src and
amr_navigation from this folder, then source it. Give every run its own
ROS_DOMAIN_ID and GZ_PARTITION so that runs cannot see each other.

Mapping (Section 16.2)
  ros2 launch amr_navigation sim_warehouse.launch.py
  ros2 launch amr_navigation slam.launch.py
  python3 drive_route.py <tag> --ros-args -p use_sim_time:=true
  python3 map_metrics.py <map_yaml> <poses_csv> <tag>

Planner comparison (Section 16.6)
  ros2 launch amr_navigation navigation.launch.py map:=<true map yaml>
  python3 planner_compare.py <tag>; python3 analyse_planners.py <tag>

Mission runs (Sections 16.3, 16.5, 16.7)
  ros2 launch amr_navigation sim_warehouse.launch.py [x:=.. y:=..]
  ros2 launch amr_navigation navigation.launch.py map:=<map yaml> \
      params_file:=<params with PRIMITIVES replaced by the path of
      nav2_smac_planner/sample_primitives/5cm_resolution/
      0.5m_turning_radius/diff/output.json>
  python3 nav_run.py <tag> <RPP|MPPI|DWB> NavFn [x0 y0 yaw0_deg] \
      --ros-args -p use_sim_time:=true
  python3 nav_analyse.py <tag>

Parameter variants used
  Section 16.3 runs: AMCL alpha1-4 0.2, max_beams 60, update_min_d 0.25,
    update_min_a 0.2 (the values before Example 16.5).
  Example 16.5: the values now in amr_nav2_params.yaml.
  Wrong initial pose: robot spawned at x:=20.0 y:=8.1, AMCL told
    20.0 13.5 0; NAV_LEGS=1 NAV_TIMEOUT=150; second run with
    recovery_alpha_slow 0.001 and recovery_alpha_fast 0.1.
