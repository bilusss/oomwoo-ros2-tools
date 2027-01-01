# Copyright 2026 makerspet.com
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
"""The node around the matcher: which beams it uses, and whose time the pose has."""

import math

from geometry_msgs.msg import TransformStamped

from nav_msgs.msg import OccupancyGrid

import numpy as np

from oomwoo_localization.global_relocalizer_node import GlobalRelocalizer

from oomwoo_localization_msgs.srv import Relocalize

import pytest

import rclpy

from sensor_msgs.msg import LaserScan

RES = 0.05
LIDAR_X = 0.07      # the LiDAR sits this far ahead of base_footprint


def _hall():
    """Return a hall of 11 x 3 m with a cupboard and a pillar, True = wall."""
    occ = np.zeros((60, 220), dtype=bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    occ[1:14, 60:80] = True
    occ[40:45, 120:124] = True
    return occ


def _scan(occ, pose, stamp):
    """Ray-cast a 10 m LiDAR on a robot at pose."""
    x, y = pose[0] + LIDAR_X * math.cos(pose[2]), pose[1] + LIDAR_X * math.sin(pose[2])
    msg = LaserScan(angle_min=-math.pi, angle_increment=2.0 * math.pi / 90,
                    range_min=0.1, range_max=10.0)
    msg.header.frame_id = 'base_scan'
    msg.header.stamp.sec = stamp
    for k in range(90):
        a = pose[2] + msg.angle_min + k * msg.angle_increment
        r = 0.0
        while not occ[int((y + r * math.sin(a)) / RES), int((x + r * math.cos(a)) / RES)]:
            r += 0.02
        msg.ranges.append(r if r <= 10.0 else math.inf)
    return msg


@pytest.fixture
def node():
    rclpy.init(domain_id=95)
    node = GlobalRelocalizer()
    grid = OccupancyGrid()
    occ = _hall()
    grid.info.resolution, (grid.info.height, grid.info.width) = RES, occ.shape
    grid.data = (occ.ravel() * 100).tolist()
    node._on_map(grid)
    mount = TransformStamped()
    mount.header.frame_id, mount.child_frame_id = 'base_footprint', 'base_scan'
    mount.transform.translation.x = LIDAR_X
    mount.transform.rotation.w = 1.0
    node.tf_buffer.set_transform_static(mount, 'test')
    yield node
    node.destroy_node()
    rclpy.shutdown()


def test_beams_beyond_max_range_and_the_time_of_the_pose(node):
    truth = (1.2, 1.9, 0.1)
    scan = _scan(_hall(), truth, stamp=42)
    assert max(r for r in scan.ranges if math.isfinite(r)) > 9.0    # the far wall
    node._on_scan(scan)
    answer = node._on_relocalize(Relocalize.Request(), Relocalize.Response())
    pose = answer.pose.pose.pose
    assert math.hypot(pose.position.x - truth[0], pose.position.y - truth[1]) < 0.1
    # the match takes seconds, and the robot may drive in the meantime: whoever
    # gets the pose has to know when it was there
    assert answer.pose.header.stamp.sec == 42
