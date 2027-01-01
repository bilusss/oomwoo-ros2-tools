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

from geometry_msgs.msg import PoseWithCovarianceStamped

from oomwoo_nav_localize.kidnap_recovery_node import KidnapRecovery, State

import pytest

import rclpy

from std_msgs.msg import Empty


@pytest.fixture
def node():
    rclpy.init(domain_id=93)
    node = KidnapRecovery()
    yield node
    node.destroy_node()
    rclpy.shutdown()


def amcl(trace):
    msg = PoseWithCovarianceStamped()
    msg.pose.covariance[0] = trace
    return msg


def test_after_a_failure_it_waits_until_it_is_told_the_pose(node):
    node.state = State.FAILED
    node._on_amcl(amcl(0.01))           # sure of itself, and wrong
    node._tick()
    assert node.state == State.FAILED
    node._on_amcl(amcl(5.0))            # nor does it begin to spin again:
    node._tick()                        # somebody else has the robot by now
    assert node.state == State.FAILED
    node._on_initialpose(PoseWithCovarianceStamped())
    assert node.state == State.TRACKING
    node._tick()                        # and now it looks after the pose again
    assert node.state == State.RECOVERING


def test_a_new_kidnap_starts_a_new_recovery(node):
    node.state = State.FAILED
    node._on_trigger(Empty())
    assert node.state == State.RECOVERING
    node._on_initialpose(PoseWithCovarianceStamped())   # its own seed, for example
    assert node.state == State.RECOVERING
