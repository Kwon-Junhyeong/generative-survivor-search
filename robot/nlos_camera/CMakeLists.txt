# nlos_camera: OV5647 camera node (ov5647_camera_node), the calibration script calibrate_raw.py, the
# parameter file and launch file.
cmake_minimum_required(VERSION 3.16)
project(nlos_camera LANGUAGES CXX)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc)

# capture and raw processing, no ROS
add_library(camera_core STATIC src/v4l2_capture.cpp src/raw_processing.cpp)
target_include_directories(camera_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  ${OpenCV_INCLUDE_DIRS})
target_link_libraries(camera_core ${OpenCV_LIBS})

add_executable(ov5647_camera_node src/ov5647_camera_node.cpp)
target_link_libraries(ov5647_camera_node camera_core)
ament_target_dependencies(ov5647_camera_node rclcpp sensor_msgs)

install(TARGETS ov5647_camera_node DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS scripts/calibrate_raw.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

ament_package()
