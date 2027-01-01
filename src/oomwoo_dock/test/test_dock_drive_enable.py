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
"""A docking driver that stays up shares cmd_vel with whatever else drives."""

from oomwoo_dock.dock_drive_node import DockDrive

import rclpy
from rclpy.parameter import Parameter

from std_msgs.msg import Bool


def test_it_drives_only_while_enabled_and_starts_each_attempt_afresh():
    rclpy.init()
    node = DockDrive()
    try:
        node.set_parameters([Parameter('exit_when_done', value=False)])
        sent = []
        node.cmd_pub.publish = lambda m: sent.append((m.linear.x, m.angular.z))
        node._on_enable(Bool(data=False))
        node.driving = False
        for _ in range(3):
            node._tick()
        assert sent == []                       # nobody asked for it

        node._on_enable(Bool(data=True))
        node._tick()
        assert node.state == 'SEARCH' and sent[-1][1] != 0.0
        node.attempts, node.confirms, node.est = 3, 7, (0.5, 0.0, 0.0)
        node.t_fix = node.get_clock().now()
        node._on_enable(Bool(data=False))
        count = len(sent)
        for _ in range(3):
            node._tick()
        assert sent[count:] == [(0.0, 0.0)]     # stops, and then says no more

        node._on_enable(Bool(data=True))
        assert node.attempts == node.confirms == 0 and node.est is None
    finally:
        node.destroy_node()
        rclpy.shutdown()
