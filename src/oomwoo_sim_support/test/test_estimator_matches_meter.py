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
"""The estimator's cleanable mask must equal the meter's, cell for cell."""

from types import SimpleNamespace

import numpy as np

from oomwoo_sim_support.coverage_meter_node import CoverageMeter

import pytest

try:
    from oomwoo_coverage import coverage_belief as belief_mod
except ImportError:
    belief_mod = None

RES = 0.05


class _Log:
    def info(self, *_):
        pass


def _room():
    g = np.zeros((80, 100), dtype=np.int8)
    g[0, :] = g[-1, :] = 100
    g[:, 0] = g[:, -1] = 100
    return g


def _wall_stub():
    g = _room()
    g[:45, 50] = 100
    return g


def _narrow_gap():
    g = _room()
    g[:, 50] = 100
    g[36:42, 50] = 0         # 0.3 m doorway, too tight for the robot
    return g


def _island():
    g = _room()
    g[30:50, 40:60] = 100
    g[10:14, 10:14] = 100
    g[20, 80] = -1           # unknown cell
    return g


@pytest.mark.skipif(belief_mod is None, reason='oomwoo_coverage not installed')
@pytest.mark.parametrize('make_grid', [_wall_stub, _narrow_gap, _island, _room])
@pytest.mark.parametrize('robot,clean,margin', [
    (0.1745, 0.20, 0.15), (0.175, 0.16, 0.15), (0.175, 0.16, 0.0)])
def test_cleanable_mask_equals_the_meter(make_grid, robot, clean, margin):
    grid = make_grid()
    h, w = grid.shape
    start = (int(1.0 / RES), int(1.0 / RES))
    meter = SimpleNamespace(
        info=SimpleNamespace(resolution=RES), robot_radius=robot,
        cleaning_radius=clean, edge_margin=margin, reachable=None,
        total_reachable=0, get_logger=lambda: _Log(),
        free=(grid >= 0) & (grid < 50))
    CoverageMeter._ensure_reachable(meter, *start)

    b = belief_mod.CoverageBelief(clean, 0.5, robot, margin)
    b.set_map(grid.reshape(-1).tolist(), w, h, RES, 0.0, 0.0)
    b.add_pose(1.0, 1.0)
    assert meter.total_reachable > 0
    assert np.array_equal(b.reachable, meter.reachable)
    assert b.total_reachable == meter.total_reachable
