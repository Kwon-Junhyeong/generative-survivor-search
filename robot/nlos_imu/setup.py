"""ament_python setup of nlos_imu: installs the `imu` executable (nlos_imu.imu_node:main)."""
from setuptools import setup

package_name = "nlos_imu"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Junhyeong Kwon",
    maintainer_email="meoruu00@gmail.com",
    description="BNO085 IMU on the Jetson I2C bus as sensor_msgs/Imu",
    license="MIT",
    entry_points={"console_scripts": ["imu = nlos_imu.imu_node:main"]},
)
