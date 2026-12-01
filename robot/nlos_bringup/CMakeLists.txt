# nlos_bringup: launch files, parameter files, URDF and display meshes of the NLOS robot. Nothing is
# compiled; the four folders are installed to share/nlos_bringup.
cmake_minimum_required(VERSION 3.16)
project(nlos_bringup NONE)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config launch meshes urdf DESTINATION share/${PROJECT_NAME})

ament_package()
