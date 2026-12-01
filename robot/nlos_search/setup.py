# ament_python package nlos_search: the sound-source search node and its planning code (nlos_search/*.py).
# Built with colcon; installs the entry point `ros2 run nlos_search search` (search_node:main). The robot starts the
# node through nlos_bringup/launch/search.launch.py instead, with the venv Python that has PyTorch.
from setuptools import setup

package_name = "nlos_search"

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
    description="Sound-source search with generated map hypotheses (the simulated method on the robot)",
    license="MIT",
    entry_points={"console_scripts": ["search = nlos_search.search_node:main"]},
)
