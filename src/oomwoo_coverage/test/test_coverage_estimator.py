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
"""coverage_estimator: what counts as covered, and when the node tracks it."""

from geometry_msgs.msg import TransformStamped

from nav_msgs.msg import OccupancyGrid

import numpy as np

from oomwoo_coverage.coverage_estimator_node import (
    CoverageBelief, CoverageEstimator)

import pytest

import rclpy

from std_msgs.msg import Bool

RES = 0.05


def at(cell):
    """Return the coordinate of a cell's centre."""
    return (cell + 0.5) * RES


def room(w=100, h=80):
    """Return the free cells of a 5 x 4 m walled room."""
    free = np.ones((h, w), dtype=bool)
    free[0] = free[-1] = False
    free[:, 0] = free[:, -1] = False
    return free


def belief(free=None, **kwargs):
    return CoverageBelief(room() if free is None else free, RES, (0.0, 0.0), **kwargs)


# ----------------------------------------------------------------- the belief
def test_sparse_poses_leave_no_gaps_in_a_pass():
    b = belief()
    for col in range(20, 84, 9):            # 0.45 m steps, the disk is 0.35 m
        assert b.add_pose(at(col), at(40))
    assert b.covered[37:44, 20:84].all()    # full width, no gaps
    assert not b.covered[:37].any() and not b.covered[44:].any()


def test_a_jump_is_not_swept_and_the_path_goes_on_from_there():
    b = belief()
    b.add_pose(at(20), at(40))
    before = b.covered.copy()
    assert not b.add_pose(at(60), at(40))
    assert (b.covered == before).all()
    assert b.add_pose(at(62), at(40))
    assert b.covered[40, 62] and not b.covered[:, 24:58].any()


def test_lift_does_not_sweep_to_the_next_pose():
    b = belief()
    b.add_pose(at(20), at(40))
    b.lift()
    assert b.add_pose(at(28), at(40))
    assert b.covered[40, 23] and b.covered[40, 25]
    assert not b.covered[:, 24].any()


def test_only_floor_connected_to_the_start_counts():
    free = room()
    free[:, 50] = False                     # a wall across the room
    b = belief(free)
    b.add_pose(1.0, 2.0)
    assert b.serviceable[:, :50].any() and not b.serviceable[:, 50:].any()
    for y in np.arange(0.2, 3.9, 0.1):
        for x in np.arange(0.2, 2.4, 0.1):
            b.lift()
            b.add_pose(float(x), float(y))
    assert b.ratio() == 1.0


@pytest.mark.parametrize('x,y', [(-3.0, 2.0), (50.0, 2.0), (1.0, -3.0), (1.0, 50.0)])
def test_poses_off_the_map_cover_nothing(x, y):
    b = belief(max_pose_step=1000.0)
    b.add_pose(1.0, 2.0)
    b.lift()
    before = b.covered.copy()
    b.add_pose(x, y)
    assert (b.covered == before).all()


def test_no_free_cell_near_the_first_pose():
    b = belief(np.zeros((80, 100), dtype=bool))
    assert b.add_pose(1.0, 2.0)
    assert b.ratio() == 0.0 and not b.covered.any()


# ------------------------------------------------------------------- the node
@pytest.fixture
def node():
    rclpy.init()
    n = CoverageEstimator()
    n.sent, n.stamp = [], 0
    n.covered_pub.publish = n.sent.append
    n.ratio_pub.publish = n.sent.append
    yield n
    n.destroy_node()
    rclpy.shutdown()


def map_msg():
    msg = OccupancyGrid()
    msg.info.height, msg.info.width = 80, 100
    msg.info.resolution = RES
    msg.data = np.where(room(), 0, 100).astype(np.int8).reshape(-1).tolist()
    return msg


def drive(n, col):
    """Put the robot on row 40 of the map and let the node track it."""
    n.stamp += 1
    t = TransformStamped()
    t.header.stamp.sec = n.stamp
    t.header.frame_id, t.child_frame_id = 'map', 'base_footprint'
    t.transform.translation.x, t.transform.translation.y = at(col), at(40)
    t.transform.rotation.w = 1.0
    n.tf_buffer.set_transform(t, 'test')
    n._sweep()


def published(n):
    """Return (ratio, covered cells) as the planner would see them."""
    n.sent.clear()
    n._publish()
    grid, ratio = n.sent
    cells = np.asarray(grid.data, dtype=np.int8).reshape(
        grid.info.height, grid.info.width)
    assert grid.header.frame_id == 'map' and set(np.unique(cells)) <= {0, 100}
    return ratio.data, cells >= 100


def test_says_nothing_before_the_map_and_zero_before_the_job(node):
    node._publish()
    assert node.sent == []
    node._on_map(map_msg())
    ratio, covered = published(node)
    assert ratio == 0.0 and not covered.any()


def test_tracks_only_while_cleaning(node):
    node._on_map(map_msg())
    drive(node, 15)                                 # driving to the start
    assert published(node)[0] == 0.0
    node._on_active(Bool(data=True))
    for col in (20, 24, 28):
        drive(node, col)
    ratio, covered = published(node)
    assert ratio > 0.0 and covered[40, 17:32].all() and not covered[:, 16].any()
    node._on_active(Bool(data=False))
    drive(node, 36)                                 # driving to the dock
    assert published(node)[0] == ratio
    node._on_active(Bool(data=True))                # and going on from there
    drive(node, 36)
    after, covered = published(node)
    assert after > ratio and covered[40, 33] and not covered[:, 32].any()


def test_a_lost_pose_leaves_the_gap_uncovered(node):
    node._on_map(map_msg())
    node._on_active(Bool(data=True))
    node._sweep()                                   # no TF yet: must not raise
    drive(node, 20)
    node.tf_buffer.clear()
    node._sweep()
    drive(node, 28)
    _, covered = published(node)
    assert covered[40, 23] and covered[40, 25] and not covered[:, 24].any()


def test_a_second_map_does_not_wipe_the_belief(node):
    node._on_map(map_msg())
    node._on_active(Bool(data=True))
    drive(node, 20)
    ratio = published(node)[0]
    node._on_map(map_msg())
    assert published(node)[0] == ratio > 0.0
