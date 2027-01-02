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
"""The coverage meter starts over for the next cleaning job."""

from geometry_msgs.msg import PoseStamped

from nav_msgs.msg import OccupancyGrid

from oomwoo_sim_support.coverage_meter_node import CoverageMeter

import pytest

import rclpy

from std_msgs.msg import Bool

from std_srvs.srv import Trigger


@pytest.fixture
def meter():
    rclpy.init()
    node = CoverageMeter()
    room = OccupancyGrid()
    room.info.width = room.info.height = 80
    room.info.resolution = 0.05
    room.data = [0] * 6400
    node._on_map(room)
    yield node
    node.destroy_node()
    rclpy.shutdown()


def drive(meter, y):
    for i in range(61):
        pose = PoseStamped()
        pose.pose.position.x, pose.pose.position.y = 0.5 + i * 0.05, y
        meter._on_pose(pose)


def test_reset_forgets_the_last_job(meter):
    meter.coverage_target = 0.05
    meter._on_active(Bool(data=True))
    drive(meter, 1.0)
    meter._report()
    first = meter._ratio()
    assert first > 0.05 and meter.target_hit
    assert meter.path_len == pytest.approx(3.0)

    sent = []
    meter.covered_pub.publish = sent.append
    answer = meter._on_reset(Trigger.Request(), Trigger.Response())
    # whoever subscribes after the answer gets the last grid: an empty one
    assert answer.success and max(sent[-1].data) == 0
    assert meter._ratio() == 0.0 and not meter.target_hit
    assert meter.path_len == 0.0

    drive(meter, 3.0)       # from elsewhere: the way there is not a jump
    assert meter._ratio() == pytest.approx(first, rel=0.01)
    assert meter.path_len == pytest.approx(3.0) and meter.pose_jumps == 0


def test_reset_before_the_map_does_no_harm():
    rclpy.init()
    node = CoverageMeter()
    try:
        assert node._on_reset(Trigger.Request(), Trigger.Response()).success
    finally:
        node.destroy_node()
        rclpy.shutdown()
