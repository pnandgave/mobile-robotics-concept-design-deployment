# Chapter 16: Mapping, Localisation and Path Planning with ROS 2

| Program | What it does |
|---|---|
| `amr_navigation/` | warehouse world and maps, Nav2, slam_toolbox and Cartographer parameters, launch files |
| `experiments/` | mapping, planner comparison and mission runs (see `experiments/README.md`) |
| `make_true_map.py` | writes the Chapter 13 warehouse grid as a Nav2 map (runs without ROS) |
| `make_world.py` | writes the warehouse as a Gazebo SDF world (runs without ROS) |

## Run

The ROS 2 packages and experiments need ROS 2 Jazzy Jalisco on Ubuntu 24.04 with Gazebo, Nav2, slam_toolbox and Cartographer. See the top-level README and Appendix D of the book for the build steps.

The files in `_out/` are the logged results of the runs reported in the chapter, so the analysis scripts can be checked without repeating the runs.
