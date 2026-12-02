cmake_minimum_required(VERSION 3.10)
project(amr_navigation)
find_package(ament_cmake REQUIRED)
install(DIRECTORY config launch maps worlds
        DESTINATION share/${PROJECT_NAME})
ament_package()
