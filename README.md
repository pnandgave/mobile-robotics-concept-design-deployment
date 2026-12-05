# Mobile Robotics: companion code

Simulation, mapping and ROS™ 2 programs for the book

**Mobile Robotics: Concept, Design and Deployment**
*An Engineer's Guide to Developing Autonomous Mobile Robots*
Pankaj B. Nandgave and Dr. Sunil J. Raykar

## What is here and what is not

The design calculations of the book (loads, wheel and track sizing, drive force, torque and power, motor and battery selection, sensor selection and the design case study) are meant to be worked by hand from the formulas and worked examples in the chapters. No programs are supplied for them.

This repository holds only the work that cannot reasonably be done by hand: simulations, mapping and localisation runs, path-planning scenarios on the warehouse map, and the ROS 2 packages and experiments of Chapters 15 and 16.

## Contents

| Folder | Chapter | Program(s) |
|---|---|---|
| `ch02` | Components and System Architecture | `subsumption.py` |
| `ch05` | Steering Mechanisms and Kinematics | `umbmark_simulation.py` |
| `ch07` | Drive Motors and Their Selection | `speed_loop_simulation.py` |
| `ch09` | Sensors for Mobile Robots | `noise_monte_carlo.py` |
| `ch10` | Localisation and State Estimation | `localization.py` |
| `ch11` | Mapping and Environment Representation | `mapping.py`, `listing_11_1.py` |
| `ch12` | Simultaneous Localisation and Mapping | `slam.py`, `listing_12_1.py` |
| `ch13` | Path Planning Algorithms | `plan_lib.py`, `planning.py`, `listing_13_1.py` |
| `ch14` | Navigation and Motion Control | `navigation.py`, `listing_14_1.py` |
| `ch15` | Introduction to ROS 2 | `amr_ws/`, `experiments/`, `listing_15_1.py` |
| `ch16` | Mapping, Localisation and Path Planning with ROS 2 | `amr_navigation/`, `experiments/`, `make_true_map.py`, `make_world.py` |
| `ch17` | Advanced Mobile Robots | `multirobot.py`, `learning.py` |

Each folder has its own README.

## Python setup (Chapters 2, 5, 7, 9 to 14 and 17)

Python 3.10 or later (tested with Python 3.13).

```
python3 -m venv mr-env
source mr-env/bin/activate        # on Windows: mr-env\Scripts\activate
pip install -r requirements.txt
```

Then, for example:

```
cd ch10
python3 localization.py
```

The programs of Chapters 2, 5, 7, 9, 10 and 11 use only the Python standard library. Chapters 12 to 14 and 17 use NumPy and SciPy, and Chapter 13 also uses scikit-image. The analysis scripts of Chapters 15 and 16 also use pandas and PyYAML. `ch14` and `ch17` import `ch13/plan_lib.py`, so keep the folders side by side as they are here.

## ROS 2 setup (Chapters 15 and 16)

The ROS 2 packages use ROS 2 Jazzy Jalisco on Ubuntu 24.04 with Gazebo Harmonic, Nav2, slam_toolbox and Cartographer, installed as described in the official ROS 2 installation guide (https://docs.ros.org/en/jazzy/Installation.html). Build the packages in a colcon workspace:

```
mkdir -p ~/amr_ws/src
cp -r ch15/amr_ws/src/* ch16/amr_navigation ~/amr_ws/src/
cd ~/amr_ws
rosdep install --from-paths src --ignore-src -y
colcon build
source install/setup.bash
ros2 launch amr_navigation sim_warehouse.launch.py
```

The scripts in `ch15/experiments` and `ch16/experiments` repeat the measurements reported in those chapters; `ch16/experiments/README.md` lists the run commands. The logged results of the runs in the book are in each chapter's `_out/` folder.

## Third-party software

The programs use, but do not include, the following open-source software, each under its own licence: Python (PSF licence), NumPy and SciPy (BSD), pandas (BSD), PyYAML (MIT), scikit-image (BSD), ROS 2, Nav2 and slam_toolbox (Apache 2.0, BSD and LGPL as stated by each project), Cartographer (Apache 2.0) and Gazebo (Apache 2.0). Motor and driver data used in `ch07` are taken from the manufacturers' datasheets cited in Chapter 7 of the book.

## Licence

The code in this repository is the authors' own work and is released under the MIT licence (see `LICENSE`), except two configuration files adapted from Nav2 (Apache-2.0) and slam_toolbox (LGPL-2.1), which keep those licences; see `THIRD_PARTY_NOTICES.md` and the `LICENSES` folder. The text and figures of the book are not covered by these licences and remain under the copyright of the authors.

## Trademarks

ROS is a trademark of Open Source Robotics Foundation. This repository is not sponsored or endorsed by Open Robotics. Other product names are trademarks of their respective owners.

## Citing

If you use this code, please cite the book (see `CITATION.cff`).
