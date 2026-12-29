# Copyright 2026 Jayadev Rana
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
Coverage-cleaning bringup: base sim + Nav2 + coverage planner + coverage meter.

Headless. The coverage_planner executes a boustrophedon sweep via Nav2; the
coverage_meter scores true coverage % and path efficiency against ground truth
and logs COVERAGE_REPORT lines the regression test asserts on.
"""

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, IncludeLaunchDescription)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    EqualsSubstitution, LaunchConfiguration, PythonExpression)

from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from oomwoo_sim_support.keepout_config import MASK_TOPIC as KEEPOUT_MASK_TOPIC
from oomwoo_sim_support.tactile_config import MAP_MARGIN


def generate_launch_description() -> LaunchDescription:
    pkg_sim = get_package_share_directory('oomwoo_sim_support')

    cleaning_radius = 0.20
    coverage_target = 0.90

    # world/map/spawn default to the primitives test_room but are overridable so
    # the same regression drives the stock living_room (with collision proxies).
    default_world = os.path.join(pkg_sim, 'worlds', 'test_room.world')
    default_map = os.path.join(pkg_sim, 'maps', 'test_room.yaml')
    reg_args = [
        DeclareLaunchArgument('world', default_value=default_world),
        DeclareLaunchArgument('map', default_value=default_map),
        DeclareLaunchArgument('x_pose', default_value='0.0'),
        DeclareLaunchArgument('y_pose', default_value='0.0'),
        DeclareLaunchArgument('yaw', default_value='0.0'),
        # planning clearance ALIGNED WITH THE REAL MACHINE: true inscribed
        # radius 0.1745 rounded up to 0.18 (~5 mm margin). A vacuum is meant
        # to touch things (that's the
        # bumper's job) — inflated clearance (the old 0.30/0.24) sealed off
        # every gap under 2x the value, which is why under-furniture never
        # happened. Contact/wedging risk is carried by the wedge-escape path.
        DeclareLaunchArgument('robot_radius', default_value='0.18'),
        # pinned so the regression gate is reproducible on any machine;
        # override robot_model:=<pkg> to run the suite against another vacuum.
        DeclareLaunchArgument('robot_model', default_value='oomwoo_one'),
        # gui:=true watches this exact regression in the Gazebo GUI
        DeclareLaunchArgument('gui', default_value='false'),
        # contact_aware:=false restores the legacy blind straight reverse escape
        # (for A/B against the bumper-directed peel-off escape)
        DeclareLaunchArgument('contact_aware', default_value='true'),
        # escape_turn_in_place:=false restores the arc escape (reverse and turn
        # at once); bumper_reflex:=false lets reactive passes keep driving into
        # a contact. Both false = the escape behaviour before they were added.
        DeclareLaunchArgument('escape_turn_in_place', default_value='true'),
        DeclareLaunchArgument('bumper_reflex', default_value='true'),
        # metres between intra-row waypoints; smaller = tighter tracking, fewer
        # cut corners (row_substep:=1.0 restores the old coarse spacing for A/B)
        DeclareLaunchArgument('row_substep', default_value='0.4'),
        # sweep each cell along its long axis to minimise turns; long_axis:=false
        # restores always-horizontal rows for A/B
        DeclareLaunchArgument('long_axis', default_value='true'),
        # execution: 'nav2' (a NavigateToPose goal per waypoint) or 'reactive'
        # (drive passes directly on /cmd_vel, transits via Nav2)
        DeclareLaunchArgument('executor', default_value='nav2'),
        # reactive-executor tuning (only used when executor:=reactive)
        DeclareLaunchArgument('v_cruise', default_value='0.35'),
        DeclareLaunchArgument('min_transit_len', default_value='0.7'),
        # escapes per run before the planner stops backing out (its default)
        DeclareLaunchArgument('max_escapes', default_value='100'),
        # absolute path to a sim-only keepout mask YAML (see
        # docs/KEEP_OUT_SIM_OPTIN.md); empty = off. Nav2's costmaps get the
        # KeepoutFilter and the coverage planner gets the same mask, so the
        # reactive executor, which drives /cmd_vel past Nav2, also stays out.
        DeclareLaunchArgument('keepout_mask', default_value=''),
        # which node tells the planner what is already clean: the ground-truth
        # coverage_meter, or the coverage_estimator, which knows only what a
        # robot knows. 'none' = nobody. The meter scores the run either way.
        DeclareLaunchArgument(
            'coverage_source', default_value='coverage_meter',
            choices=['coverage_meter', 'coverage_estimator', 'none']),
        # tactile:=true (or 1): bump_map records every bumper contact, the
        # global Nav2 costmap marks them and the planner keeps its waypoints and
        # reactive passes clear of them (tactile:=false, the default, is the old
        # run)
        DeclareLaunchArgument('tactile', default_value='false'),
        # tactile_map:=<file>: keep the contacts across runs (bump_map map_file)
        DeclareLaunchArgument('tactile_map', default_value=''),
        DeclareLaunchArgument('tactile_disc', default_value='0.10'),
        # bump_stop_sec:=0 leaves a Nav2 goal alone that drives into a contact
        # the robot has learned on the way (for A/B)
        DeclareLaunchArgument('bump_stop_sec', default_value='0.6'),
        # EXPERIMENT: cables:=true keeps Nav2 and the planner away from the cables
        # in /cable_memory/grid (instead of the bump map); who publishes them is
        # started beside this launch
        DeclareLaunchArgument('enable_cameras', default_value='false'),
        DeclareLaunchArgument('torch', default_value='false'),
        DeclareLaunchArgument('cables', default_value='false'),
    ]
    cables = LaunchConfiguration('cables')
    coverage_source = LaunchConfiguration('coverage_source')
    robot_radius = ParameterValue(
        LaunchConfiguration('robot_radius'), value_type=float)
    # The METER always scores against the true robot geometry, never the
    # planner's clearance. robot_radius above is planning conservatism (Nav2
    # margin); if the meter shared it, a more timid planner would shrink the
    # denominator and score HIGHER while cleaning LESS. Floor the planner
    # won't enter must count against the score.
    true_robot_radius = 0.1745

    base = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_sim, 'launch', 'sim_bringup.launch.py')),
        launch_arguments={
            'world': LaunchConfiguration('world'),
            'map': LaunchConfiguration('map'),
            'x_pose': LaunchConfiguration('x_pose'),
            'y_pose': LaunchConfiguration('y_pose'),
            'yaw': LaunchConfiguration('yaw'),
            'robot_model': LaunchConfiguration('robot_model'),
            'gui': LaunchConfiguration('gui'),
            'keepout_mask': LaunchConfiguration('keepout_mask'),
            'tactile': LaunchConfiguration('tactile'),
            'tactile_map': LaunchConfiguration('tactile_map'),
            'tactile_disc': LaunchConfiguration('tactile_disc'),
            'enable_cameras': LaunchConfiguration('enable_cameras'),
            'torch': LaunchConfiguration('torch'),
            'cables': cables,
        }.items())

    coverage_meter = Node(
        package='oomwoo_sim_support', executable='coverage_meter', output='screen',
        parameters=[{'cleaning_radius': cleaning_radius,
                     'robot_radius': true_robot_radius,
                     'coverage_target': coverage_target, 'use_sim_time': True}],
        remappings=[('map', '/map'),
                    ('ground_truth/pose', '/ground_truth/pose'),
                    ('cleaning_active', '/coverage_planner/cleaning_active')])

    # same radii as the meter, so both count the same floor
    coverage_estimator = Node(
        package='oomwoo_coverage', executable='coverage_estimator', output='screen',
        condition=IfCondition(
            EqualsSubstitution(coverage_source, 'coverage_estimator')),
        parameters=[{'cleaning_radius': cleaning_radius,
                     'robot_radius': true_robot_radius, 'use_sim_time': True}],
        remappings=[('map', '/map'),
                    ('cleaning_active', '/coverage_planner/cleaning_active')])

    # row_overlap 0.0 is what this gate has always run: the planner rounds the
    # pass spacing to whole map cells, and on the 0.05 m grid anything under
    # ~6% (the old 0.05 included) rounds to one full 0.40 m swath. Real overlap
    # (0.10 -> 0.35 m) closes seams left by ~1-3 cm localization error, but the
    # meter scores efficiency against the full swath, so it costs ~12% here.
    coverage_planner = Node(
        package='oomwoo_coverage', executable='coverage_planner', output='screen',
        parameters=[{'cleaning_radius': cleaning_radius, 'robot_radius': robot_radius,
                     'coverage_target': coverage_target, 'row_overlap': 0.0, 'max_retries': 1,
                     'contact_aware_escape': ParameterValue(
                         LaunchConfiguration('contact_aware'), value_type=bool),
                     'escape_turn_in_place': ParameterValue(
                         LaunchConfiguration('escape_turn_in_place'), value_type=bool),
                     'bumper_reflex': ParameterValue(
                         LaunchConfiguration('bumper_reflex'), value_type=bool),
                     'row_substep_m': ParameterValue(
                         LaunchConfiguration('row_substep'), value_type=float),
                     'long_axis_sweep': ParameterValue(
                         LaunchConfiguration('long_axis'), value_type=bool),
                     'executor': LaunchConfiguration('executor'),
                     'v_cruise': ParameterValue(
                         LaunchConfiguration('v_cruise'), value_type=float),
                     'min_transit_len': ParameterValue(
                         LaunchConfiguration('min_transit_len'), value_type=float),
                     'max_escapes': ParameterValue(
                         LaunchConfiguration('max_escapes'), value_type=int),
                     # same spellings as sim_bringup's tactile (true/false/1/0)
                     'use_bump_map': ParameterValue(PythonExpression(
                         ["str(__import__('oomwoo_sim_support.tactile_config', "
                          "fromlist=['parse_flag']).parse_flag('",
                          LaunchConfiguration('tactile'), "') or '", cables,
                          "' == 'true')"]),
                         value_type=bool),
                     'bump_stop_sec': ParameterValue(
                         LaunchConfiguration('bump_stop_sec'), value_type=float),
                     # the body may be over a cable, the wheels may not
                     'bump_stop_radius': ParameterValue(PythonExpression(
                         ["0.12 if '", cables, "' == 'true' else 0.17"]),
                         value_type=float),
                     # a cable counts next to a wall too
                     'bump_map_margin': ParameterValue(PythonExpression(
                         ["0.0 if '", cables, "' == 'true' else ", str(MAP_MARGIN)]),
                         value_type=float),
                     'use_sim_time': True}],
        remappings=[('map', '/map'),
                    ('coverage_ratio', ['/', coverage_source, '/ratio']),
                    ('covered_grid', ['/', coverage_source, '/covered_grid']),
                    ('bump_map', PythonExpression(
                        ["'/cable_memory/grid' if '", cables,
                         "' == 'true' else '/bump_map'"])),
                    ('bump_map/forget', PythonExpression(
                        ["'/cable_memory/forget' if '", cables,
                         "' == 'true' else '/bump_map/forget'"])),
                    ('navigate_to_pose', '/navigate_to_pose'),
                    ('keepout_filter_mask', KEEPOUT_MASK_TOPIC)])

    # No fixed timers: the meter self-gates on /map + /ground_truth, and the
    # planner self-gates on /amcl_pose + the Nav2 action server (retrying until
    # ready). cleaning_active is latched, so meter accounting can't miss the
    # planner's start regardless of launch order.
    return LaunchDescription(reg_args + [
        base,
        coverage_meter,
        coverage_estimator,
        coverage_planner,
    ])
