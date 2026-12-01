"""Install script of the ament_python package nlos_viewer: the `viewer` executable (nlos_viewer.viewer_node:main)
and the web files under share/nlos_viewer/web. A new file in web/ must be added here and to WEB_FILES of viewer_node.
"""
from setuptools import setup

package_name = "nlos_viewer"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/web", ["web/index.html", "web/style.css", "web/app.js", "web/view3d.js",
                                            "web/icons.js", "web/demo.js", "web/pipeline.js", "web/state.js",
                                            "web/show.html", "web/show.css", "web/show.js"]),
        ("share/" + package_name + "/web/vendor", ["web/vendor/three.module.min.js", "web/vendor/OrbitControls.js",
                                                   "web/vendor/STLLoader.js", "web/vendor/LICENSE.three.txt",
                                                   "web/vendor/pretendard-400.woff2", "web/vendor/pretendard-500.woff2",
                                                   "web/vendor/pretendard-600.woff2", "web/vendor/LICENSE.pretendard.txt"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Junhyeong Kwon",
    maintainer_email="meoruu00@gmail.com",
    description="Phone viewer and joystick for the NLOS robot",
    license="MIT",
    entry_points={"console_scripts": ["viewer = nlos_viewer.viewer_node:main"]},
)
