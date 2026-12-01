# nlos_base: ros2_control hardware plugin for the Arduino Nano drive board (libnlos_base, exported through
# nlos_base.xml) and the protocol unit tests.
cmake_minimum_required(VERSION 3.16)
project(nlos_base LANGUAGES CXX)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)

# protocol + serial code, shared by the plugin and the tests
add_library(nano_link STATIC src/nano_protocol.cpp src/serial_port.cpp)
set_target_properties(nano_link PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(nano_link PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>)

add_library(${PROJECT_NAME} SHARED src/nano_system.cpp)
# plain signature: ament_target_dependencies() below uses it too, and CMake forbids mixing
target_link_libraries(${PROJECT_NAME} nano_link)
ament_target_dependencies(${PROJECT_NAME} hardware_interface pluginlib rclcpp rclcpp_lifecycle)
pluginlib_export_plugin_description_file(hardware_interface nlos_base.xml)

install(TARGETS ${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_nano_protocol test/test_nano_protocol.cpp)
  target_link_libraries(test_nano_protocol nano_link)
endif()

ament_export_include_directories(include/${PROJECT_NAME})
ament_export_libraries(${PROJECT_NAME})
ament_export_dependencies(hardware_interface pluginlib rclcpp rclcpp_lifecycle)
ament_package()
