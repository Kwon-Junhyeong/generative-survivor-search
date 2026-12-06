# ament_python setup of nlos_search: installs the `search` executable (nlos_search.search_node:main).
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
