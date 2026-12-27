# Copyright 2026 bilusss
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
"""bump_map and the planner agree on which contacts the map explains (one margin, one shape)."""
from types import MethodType, SimpleNamespace

import numpy as np
from oomwoo_clean.bump_map_node import explained_by_map
from oomwoo_coverage.coverage_planner_node import CoveragePlanner
import pytest

W = H = 40
RES = 0.05


def _grid(seed):
    rng = np.random.default_rng(seed)
    data = np.zeros((H, W), dtype=np.int8)
    data[rng.random((H, W)) < 0.03] = 100          # lone obstacles: shape shows
    data[rng.random((H, W)) < 0.02] = -1           # and unknown cells
    info = SimpleNamespace(
        width=W, height=H, resolution=RES,
        origin=SimpleNamespace(position=SimpleNamespace(x=0.0, y=0.0)))
    return info, data


@pytest.mark.parametrize('margin', [0.05, 0.10, 0.15, 0.20, 0.30])
@pytest.mark.parametrize('seed', [1, 2])
def test_both_sides_block_the_same_cells(margin, seed):
    info, data = _grid(seed)
    msg = SimpleNamespace(
        info=SimpleNamespace(width=W, height=H, resolution=RES), data=data.flatten().tolist())
    me = SimpleNamespace(map_msg=msg, robot_radius=0.1, keepout=None, use_bump_map=True,
                         bump_map_margin=margin, explained=None)
    MethodType(CoveragePlanner._build_masks, me)()
    in_bump_map = np.array([
        [explained_by_map((i + 0.5) * RES, (j + 0.5) * RES, info, data.flatten(), margin)
         for i in range(W)] for j in range(H)])
    assert in_bump_map.any() and (~in_bump_map).any()
    assert (me.explained == in_bump_map).all()
