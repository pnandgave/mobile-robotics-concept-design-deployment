# Third-party notices

Everything in this repository is the authors' own work under the MIT licence (see `LICENSE`), except the two files below. Each was adapted from an open-source project and keeps that project's licence.

| File | Adapted from | Licence | What was changed |
|---|---|---|---|
| `ch16/amr_navigation/config/amr_nav2_params.yaml` | `nav2_bringup/params/nav2_params.yaml`, Nav2 (Jazzy 1.3.13), https://github.com/ros-navigation/navigation2 | Apache-2.0 (`LICENSES/Apache-2.0.txt`) | footprint, speed and acceleration limits, costmap layers, AMCL and controller parameters set for the running-example robot; changes are marked by comments in the file |
| `ch16/amr_navigation/config/slam_toolbox_params.yaml` | `config/mapper_params_online_async.yaml`, slam_toolbox 2.8.5 (Jazzy), https://github.com/SteveMacenski/slam_toolbox | LGPL-2.1 (`LICENSES/LGPL-2.1.txt`) | base frame, scan topic and mode changed for the running example |

`ch16/amr_navigation/config/cartographer_amr_2d.lua` was written for this book from the option names documented by cartographer_ros (Apache-2.0); it does not copy a Cartographer file.

The programs use, but do not include, third-party libraries and tools (Python, NumPy, SciPy, scikit-image, pandas, PyYAML, ROS 2, Nav2, slam_toolbox, Cartographer, Gazebo, ros2_control). Each is distributed by its own project under its own licence.
