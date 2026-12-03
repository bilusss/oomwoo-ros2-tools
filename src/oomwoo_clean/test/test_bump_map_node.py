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
"""A real bump_map node: a bump is placed, published, saved and forgotten; live parameters."""

import math
from types import SimpleNamespace

from oomwoo_clean.bump_map_node import BumpMap, load_contacts
from oomwoo_msgs.msg import BumpEvent
import pytest
import rclpy
from rclpy.parameter import Parameter


@pytest.fixture
def node_factory():
    nodes = []

    def make(*params):
        args = ['--ros-args']
        for p in params:
            args += ['-p', p]
        rclpy.init(args=args)
        n = BumpMap()
        nodes.append(n)
        return n
    yield make
    for n in nodes:
        n.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


def test_a_bump_is_placed_published_saved_and_forgotten(node_factory, tmp_path):
    path = tmp_path / 'tactile.json'
    node = node_factory(f'map_file:={path}', 'place_along:=heading', 'clear_radius:=0.06')
    events = []
    node.event_pub = SimpleNamespace(publish=events.append)
    node.frame = 'map'
    now = node.get_clock().now()
    node._hist.append((now, 1.0, 2.0, math.pi / 2))      # facing +y
    assert node._register('left', now)
    # 0.18 m out along the heading, 45 deg to the left
    x, y, side, rx, ry, rth = node.pts[0]
    d = 0.18 * math.sqrt(0.5)
    assert abs(x - (1.0 - d)) < 1e-9 and abs(y - (2.0 + d)) < 1e-9
    assert (side, rx, ry) == ('left', 1.0, 2.0) and abs(rth - math.pi / 2) < 1e-12
    assert len(events) == 1 and events[0].side == BumpEvent.SIDE_LEFT
    assert abs(events[0].contact.x - x) < 1e-9 and events[0].header.frame_id == 'map'
    assert [c[:3] for c in load_contacts(str(path), 'map')] == [(round(x, 4), round(y, 4), 'left')]
    # the robot drives over the spot: the contact goes, from the file too
    node._hist.append((now, x + 0.03, y, 0.0))
    node._forget_driven_through()
    assert node.pts == [] and node.cells == {}
    assert load_contacts(str(path), 'map') == []


def test_place_along_approach_is_the_default(node_factory):
    node = node_factory()
    assert node.place_along == 'approach' and node.clear_r == 0.0
    node.event_pub = SimpleNamespace(publish=lambda ev: None)
    node.frame = 'map'
    now = node.get_clock().now()
    # moving along +x while facing +y (turning): the estimate follows the motion
    node._hist.append((now, 0.0, 0.0, math.pi / 2))
    node._hist.append((now, 0.1, 0.0, math.pi / 2))
    assert node._register('both', now)
    x, y = node.pts[0][:2]
    assert abs(x - 0.28) < 1e-9 and abs(y) < 1e-9


def test_live_parameters_are_checked(node_factory):
    node = node_factory('clear_radius:=0.06')
    bad = node._on_params([Parameter('clear_radius', value=0.2)])
    assert not bad.successful and node.clear_r == 0.06
    assert not node._on_params([Parameter('contact_radius', value=0.05)]).successful
    assert not node._on_params([Parameter('place_along', value='sideways')]).successful
    node._costmap_dirty = False
    assert node._on_params([Parameter('bumper_radius', value=0.18)]).successful
    assert node.bumper_r == 0.18 and node._costmap_dirty


def test_bad_start_values_fall_back(node_factory):
    node = node_factory('clear_radius:=0.5', 'place_along:=sideways')
    assert node.clear_r == 0.0 and node.place_along == 'approach'
