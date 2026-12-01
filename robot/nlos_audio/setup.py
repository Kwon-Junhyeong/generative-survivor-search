"""ament_python setup of nlos_audio: installs the `capture` executable (nlos_audio.capture_node:main)."""
from setuptools import setup

package_name = "nlos_audio"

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
    description="Capture of the ReSpeaker XVF3800 microphones",
    license="MIT",
    entry_points={"console_scripts": ["capture = nlos_audio.capture_node:main"]},
)
