from glob import glob

from setuptools import find_packages, setup

package_name = "mobile_manipulation"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/rviz", glob("rviz/*.rviz")),
        ("share/" + package_name + "/meshes", glob("meshes/*.stl")),
    ],
    install_requires=["setuptools", "pyyaml"],
    zip_safe=True,
    maintainer="EECS C106A Team",
    maintainer_email="your-team@berkeley.edu",
    description="Mission supervisor for TurtleBot3 + SO-101 mobile manipulation",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "fake_block_publisher = mobile_manipulation.fake_block_publisher:main",
            "vision_pose_node = mobile_manipulation.vision_pose_node:main",
            "standoff_calculator = mobile_manipulation.standoff_calculator:main",
            "so101_arm_planner = mobile_manipulation.so101_arm_planner:main",
            "state_machine = mobile_manipulation.state_machine:main",
            "state_machine_menu = mobile_manipulation.state_machine_menu:main",
            "scan_resampler = mobile_manipulation.scan_resampler:main",
        ],
    },
)
