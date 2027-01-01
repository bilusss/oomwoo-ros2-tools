# Copyright 2026 OOMWOO
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Clean from the dock and come home to charge, in simulation.

The robot wakes up in the dock of test_room_dock and waits for a command:

  ros2 launch oomwoo_sim_support dock_cycle.launch.py
  ros2 service call /dock_cycle/start std_srvs/srv/Trigger     (also pause, dock, stop)
  ros2 topic echo /dock_cycle/status

It leaves the dock, cleans, comes home when the battery is low, charges, goes on
where it was, and comes home again when the floor is done. The battery lives
battery_speedup times as fast as a real one: at 20 it lasts for about 6 minutes
of cleaning.

For another world give world, map and the pose of the dock's mouth in the map,
with yaw pointing into the bay, and the robot's pose in the dock.

To carry the robot off while it works, somewhere at random:

  ros2 service call /kidnap_injector/kidnap std_srvs/srv/Trigger

localization_manager notices it, finds the new pose, and the robot goes on. With
accept_confidence:=2.0 no pose is good enough, and it has to find the dock by its
beacon.
"""

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    """Start the coverage stack, the docking nodes, the battery and the cycle."""
    pkg_sim = get_package_share_directory('oomwoo_sim_support')
    args = [
        DeclareLaunchArgument(
            'world', default_value=os.path.join(
                pkg_sim, 'worlds', 'test_room_dock.world')),
        DeclareLaunchArgument(
            'map', default_value=os.path.join(
                pkg_sim, 'maps', 'test_room_dock.yaml')),
        DeclareLaunchArgument('x_pose', default_value='-1.0355'),
        DeclareLaunchArgument('y_pose', default_value='-1.0'),
        DeclareLaunchArgument('yaw', default_value='0.0'),
        DeclareLaunchArgument('dock_x', default_value='-0.985'),
        DeclareLaunchArgument('dock_y', default_value='-1.0'),
        DeclareLaunchArgument('dock_yaw_deg', default_value='180.0'),
        DeclareLaunchArgument('executor', default_value='reactive'),
        DeclareLaunchArgument('battery_start', default_value='1.0'),
        DeclareLaunchArgument('battery_speedup', default_value='20.0'),
        DeclareLaunchArgument('battery_charge_w', default_value='40.0'),
        DeclareLaunchArgument('accept_confidence', default_value='0.15'),
        DeclareLaunchArgument('gui', default_value='false'),
    ]
    dock = {name: ParameterValue(LaunchConfiguration(name), value_type=float)
            for name in ('dock_x', 'dock_y', 'dock_yaw_deg')}
    sim_time = {'use_sim_time': True}

    def include(name, arguments):
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(pkg_sim, 'launch', name)),
            launch_arguments=arguments.items())

    return LaunchDescription(args + [
        include('coverage_regression.launch.py', {
            'autostart': 'false',
            **{name: LaunchConfiguration(name) for name in (
                'world', 'map', 'x_pose', 'y_pose', 'yaw', 'executor', 'gui')}}),
        include('dock_sim.launch.py', {
            'auto_start': 'false', 'exit_when_done': 'false',
            **{name: LaunchConfiguration(name) for name in dock}}),
        Node(package='oomwoo_sim_support', executable='battery_sim', output='screen',
             parameters=[sim_time, dock, {
                 'start': ParameterValue(
                     LaunchConfiguration('battery_start'), value_type=float),
                 'speedup': ParameterValue(
                     LaunchConfiguration('battery_speedup'), value_type=float),
                 'charge_w': ParameterValue(
                     LaunchConfiguration('battery_charge_w'), value_type=float)}],
             remappings=[('cleaning_active', '/coverage_planner/cleaning_active')]),
        Node(package='oomwoo_dock', executable='dock_cycle', output='screen',
             parameters=[sim_time, dock]),
        Node(package='oomwoo_dock', executable='dock_search', output='screen',
             parameters=[sim_time],
             remappings=[('~/beacon_bearing', '/dock_detector/beacon_bearing')]),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('oomwoo_localization'), 'launch',
                'localization_recovery.launch.py')),
            launch_arguments={
                'accept_confidence': LaunchConfiguration('accept_confidence')}.items()),
        Node(package='oomwoo_sim_support', executable='kidnap_injector', output='screen',
             parameters=[sim_time]),
    ])
