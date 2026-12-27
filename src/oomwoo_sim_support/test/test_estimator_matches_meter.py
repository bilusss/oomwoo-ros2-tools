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
"""Given the same poses, coverage_estimator and coverage_meter must agree."""

import math

from geometry_msgs.msg import PoseStamped

from nav_msgs.msg import OccupancyGrid

import numpy as np

from oomwoo_coverage.coverage_estimator_node import CoverageBelief

from oomwoo_sim_support.coverage_meter_node import CoverageMeter

import pytest

import rclpy
from rclpy.parameter import Parameter

from std_msgs.msg import Bool

RES = 0.05


def rooms():
    empty = np.zeros((80, 100), dtype=np.int8)
    empty[0] = empty[-1] = 100
    empty[:, 0] = empty[:, -1] = 100
    wall_stub = empty.copy()
    wall_stub[:45, 50] = 100
    tight_door = empty.copy()
    tight_door[:, 50] = 100
    tight_door[36:42, 50] = 0       # 0.3 m wide: the robot does not fit
    furnished = empty.copy()
    furnished[30:50, 40:60] = 100
    furnished[10:14, 10:14] = 100
    furnished[20, 80] = -1          # one unknown cell
    return {'empty': empty, 'wall_stub': wall_stub,
            'tight_door': tight_door, 'furnished': furnished}


@pytest.mark.parametrize('grid', rooms().values(), ids=rooms().keys())
@pytest.mark.parametrize('robot,clean,margin', [
    (0.1745, 0.20, 0.15),           # coverage_regression.launch.py
    (0.175, 0.16, 0.15),            # both nodes' defaults
    (0.175, 0.16, 0.0)])
def test_same_poses_same_coverage(grid, robot, clean, margin):
    rclpy.init()
    meter = CoverageMeter()
    try:
        meter.robot_radius, meter.cleaning_radius = robot, clean
        meter.edge_margin = margin
        msg = OccupancyGrid()
        msg.info.height, msg.info.width = grid.shape
        msg.info.resolution = RES
        msg.data = grid.reshape(-1).tolist()
        meter._on_map(msg)
        meter._on_active(Bool(data=True))
        belief = CoverageBelief(
            (grid >= 0) & (grid < 50), RES, (0.0, 0.0), cleaning_radius=clean,
            robot_radius=robot, edge_margin=margin)
        for i in range(600):        # a spiral out from (1.2, 2.0), 1-2 cm steps
            r, a = 0.0015 * i, 0.03 * i
            x, y = 1.2 + r * math.cos(a), 2.0 + r * math.sin(a)
            pose = PoseStamped()
            pose.pose.position.x, pose.pose.position.y = x, y
            meter._on_pose(pose)
            belief.add_pose(x, y)
        assert meter.total_reachable > 0
        assert np.array_equal(belief.serviceable, meter.reachable)
        assert np.array_equal(belief.covered, meter.covered)
        assert belief.ratio() == pytest.approx(meter._ratio()) and belief.ratio() > 0
    finally:
        meter.destroy_node()
        rclpy.shutdown()


def test_same_parameter_defaults():
    from oomwoo_coverage.coverage_estimator_node import CoverageEstimator
    rclpy.init()
    meter, estimator = CoverageMeter(), CoverageEstimator()
    try:
        for name in ('cleaning_radius', 'robot_radius', 'edge_margin', 'max_pose_step_m'):
            assert meter.get_parameter(name).type_ == Parameter.Type.DOUBLE
            assert estimator.get_parameter(name).value == meter.get_parameter(name).value, name
    finally:
        meter.destroy_node()
        estimator.destroy_node()
        rclpy.shutdown()
