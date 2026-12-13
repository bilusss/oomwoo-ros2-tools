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
"""Pure-numpy checks of the belief-based coverage core."""

import math

import numpy as np

from oomwoo_coverage.coverage_belief import CoverageBelief

RES = 0.05


def make(w=100, h=100, radius=0.16, step=0.5, walls=None, origin=(0.0, 0.0)):
    grid = np.zeros((h, w), dtype=np.int8)
    if walls is not None:
        grid[walls] = 100
    b = CoverageBelief(radius, step)
    b.set_map(grid.reshape(-1).tolist(), w, h, RES, origin[0], origin[1])
    return b


def test_disk_area_is_about_pi_r_squared():
    b = make()
    assert b.add_pose(2.5, 2.5)
    area = int(b.covered.sum()) * RES * RES
    assert abs(area - math.pi * 0.16 ** 2) / (math.pi * 0.16 ** 2) < 0.15


def test_straight_segment_leaves_no_gaps():
    b = make()
    x = 1.0
    b.add_pose(x, 2.5)
    while x < 4.0:
        x += 0.4        # 0.4 m steps: much longer than a cell
        b.add_pose(x, 2.5)
    row = b.covered[50]
    xs = np.where(row)[0]
    assert xs.min() <= 20 and xs.max() >= 80
    assert row[xs.min():xs.max() + 1].all()
    # full swath width everywhere along the path
    col_heights = b.covered[:, 30:70].sum(axis=0)
    assert col_heights.min() >= 2 * 3 + 1


def test_jump_is_not_swept_and_is_counted():
    b = make()
    b.add_pose(1.0, 1.0)
    assert not b.add_pose(4.0, 4.0)
    assert b.jumps == 1
    assert not b.covered[80:, 80:].any()
    assert not b.covered[40:60, 40:60].any()      # nothing between the poses
    assert b.add_pose(4.1, 4.0)                   # restarted from the new pose
    assert b.covered[80, 82]
    assert b.jumps == 1


def test_grid_encoding_matches_the_meter():
    walls = (slice(0, 100), slice(60, 62))
    b = make(walls=walls)
    b.add_pose(2.0, 2.0)
    b.add_pose(2.3, 2.0)
    data = b.grid_data()
    ref = np.zeros((100, 100), dtype=np.int8)
    ref[b.covered & b.reachable] = 100
    assert data == ref.reshape(-1).tolist()
    assert set(data) == {0, 100}
    assert len(data) == 100 * 100


def test_ratio_counts_reachable_cells_only():
    # a wall splits the room; the right side is unreachable from the start
    b = make(walls=(slice(0, 100), slice(50, 51)))
    b.add_pose(1.0, 2.5)
    assert 0 < b.total_reachable < 50 * 100
    assert not b.reachable[:, 60:].any()
    r1 = b.ratio()
    assert 0.0 < r1 < 0.05
    # sweeping the whole reachable half drives the ratio to ~1
    for y in np.arange(0.1, 5.0, 0.1):
        for x in np.arange(0.1, 2.5, 0.25):
            b.add_pose(float(x), float(y))
            b.restart_path()
    assert b.ratio() > 0.95
    # a pose in the unreachable half cannot count
    b.add_pose(4.0, 2.5)
    assert b.ratio() <= 1.0


def test_no_stamping_before_the_map():
    b = CoverageBelief(0.16, 0.5)
    assert not b.has_map
    assert not b.add_pose(1.0, 1.0)
    assert b.ratio() == 0.0
    assert b.last_xy is None
    b.set_map([0] * 100, 10, 10, RES, 0.0, 0.0)
    assert not b.covered.any()


def test_restart_path_prevents_bridging():
    joined = make()
    joined.add_pose(1.0, 1.0)
    joined.add_pose(1.5, 1.0)
    assert joined.covered[20, 25]
    split = make()
    split.add_pose(1.0, 1.0)
    split.restart_path()
    split.add_pose(1.5, 1.0)
    assert not split.covered[20, 25]
    assert split.jumps == 0
