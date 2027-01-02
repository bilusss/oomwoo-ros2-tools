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
"""What localization_manager does with the relocalizer's answer, and after it."""

import math
import time

from geometry_msgs.msg import TransformStamped

from oomwoo_localization.localization_manager_node import LocalizationManager

from oomwoo_localization_msgs.srv import Relocalize

import pytest

import rclpy

from std_msgs.msg import Float32


@pytest.fixture
def manager():
    rclpy.init(domain_id=95, args=[
        '--ros-args', '-p', 'lost_hold_s:=0.0', '-p', 'recheck_after_s:=0.2'])
    node = LocalizationManager()
    node.searches, node.poses = 0, []
    node.init_pub.publish = node.poses.append

    def search():
        node.searches += 1
        node.state = 'relocalizing'

    node._relocalize = search
    yield node
    node.destroy_node()
    rclpy.shutdown()


def _quality(node, value, times=3):
    for _ in range(times):
        node._on_quality(Float32(data=value))
        time.sleep(0.01)


def _answer(node, confidence, x=0.0, y=0.0, yaw=0.0, sec=0):
    """Hand the node an answer of global_relocalizer, and return what it makes of it."""
    answer = Relocalize.Response(confidence=confidence)
    answer.pose.header.stamp.sec = sec
    answer.pose.pose.pose.position.x, answer.pose.pose.pose.position.y = x, y
    answer.pose.pose.pose.orientation.z = math.sin(yaw / 2.0)
    answer.pose.pose.pose.orientation.w = math.cos(yaw / 2.0)
    future = rclpy.task.Future()
    future.set_result(answer)
    node._result(future)


def test_it_looks_again_when_a_commit_has_not_helped(manager):
    _quality(manager, 0.2)
    assert manager.searches == 1
    _answer(manager, 0.3)
    _quality(manager, 0.2)
    assert manager.searches == 1            # TF may still show the old pose
    time.sleep(0.25)
    _quality(manager, 0.2)
    assert manager.searches == 2


def test_it_is_content_when_a_commit_has_helped(manager):
    _quality(manager, 0.2)
    _answer(manager, 0.3)
    _quality(manager, 0.9)
    time.sleep(0.25)
    _quality(manager, 0.6)
    assert manager.searches == 1


def test_it_still_looks_for_the_pose_after_a_fallback(manager):
    _quality(manager, 0.2)
    _answer(manager, 0.01)                  # too close to call: the fallback's turn
    time.sleep(0.25)
    _quality(manager, 0.2)
    assert manager.searches == 1 and not manager.poses
    _quality(manager, 0.9)                  # the fallback has brought it home
    _quality(manager, 0.2)
    assert manager.searches == 2


def test_the_pose_is_moved_on_by_the_odometry_since_the_scan(manager):
    for sec, x, yaw in ((40, 5.0, 0.0), (55, 6.0, math.pi / 2.0)):
        way = TransformStamped()
        way.header.frame_id, way.child_frame_id = 'odom', 'base_footprint'
        way.header.stamp.sec = sec
        way.transform.translation.x = x
        way.transform.rotation.z = math.sin(yaw / 2.0)
        way.transform.rotation.w = math.cos(yaw / 2.0)
        manager.tf_buffer.set_transform(way, 'test')
    _answer(manager, 0.3, x=2.0, y=3.0, yaw=math.pi / 2.0, sec=40)
    pose = manager.poses[0].pose.pose       # a metre ahead, then a turn to the left
    assert (pose.position.x, pose.position.y) == pytest.approx((2.0, 4.0))
    assert abs(pose.orientation.z) == pytest.approx(1.0)
    assert manager.poses[0].header.stamp.sec == 55
