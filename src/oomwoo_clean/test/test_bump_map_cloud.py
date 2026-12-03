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
"""The bump costmap for a Nav2 StaticLayer, the map-explains rule, forgetting, keeping."""

from collections import deque
import math
from types import MethodType, SimpleNamespace

from builtin_interfaces.msg import Time as TimeMsg
from nav_msgs.msg import OccupancyGrid
from oomwoo_clean.bump_map_node import (
    arc_explained, BumpMap, costmap_data, disc_cells, load_contacts, near_obstacle,
    save_contacts)


def test_radius_zero_keeps_only_the_occupied_cells():
    assert disc_cells({(3, 4): 2, (5, 5): 1}, 1, 0) == [(3, 4), (5, 5)]


def test_cells_below_min_hits_stay_out():
    assert disc_cells({(3, 4): 2, (5, 5): 1}, 2, 0) == [(3, 4)]


def test_a_contact_grows_to_a_disc():
    cells = disc_cells({(0, 0): 1}, 1, 2)
    assert len(cells) == 13                       # radius 2 cells: 13 cells
    assert (2, 0) in cells and (0, -2) in cells and (1, 1) in cells
    assert (2, 1) not in cells


def test_overlapping_discs_list_each_cell_once():
    # two radius-1 discs (5 cells each) side by side share 2 cells
    assert len(disc_cells({(0, 0): 1, (1, 0): 1}, 1, 1)) == 8


def _info(width=10, height=10):
    return SimpleNamespace(width=width, height=height, resolution=0.05, origin=SimpleNamespace(
        position=SimpleNamespace(x=0.0, y=0.0)))


def test_costmap_data_draws_discs_on_the_map_grid_only():
    info = _info(6, 4)
    data = costmap_data([(0, 0), (8, 8)], info, 1)
    assert len(data) == 24
    # (0, 0) and its on-map neighbours; (8, 8) is off the map and too far to show
    assert [i for i, v in enumerate(data) if v == 100] == [0, 1, 6]
    # no information elsewhere: the layer leaves those cells alone
    assert set(data) == {-1, 100}


def _map(width=10, height=10):
    info = _info(width, height)
    data = [0] * (width * height)
    data[5 * width + 0] = 100                  # an obstacle cell at (0.025, 0.275)
    return info, data


def test_near_obstacle_looks_within_the_tolerance():
    info, data = _map()
    assert near_obstacle(0.125, 0.275, info, data, 0.10)       # 2 cells away
    assert not near_obstacle(0.325, 0.275, info, data, 0.10)   # 6 cells away
    data[5 * 10 + 9] = -1                                       # unknown explains too
    assert near_obstacle(0.425, 0.275, info, data, 0.05)
    assert near_obstacle(5.0, 5.0, info, data, 0.05)            # off the map: unknown


def _room():
    # 2 x 2 m, a wall along y >= 1.5 m (rows 30..39)
    info = _info(40, 40)
    data = [0] * 1600
    for iy in range(30, 40):
        for ix in range(40):
            data[iy * 40 + ix] = 100
    return info, data


def test_the_half_that_fired_must_reach_a_mapped_obstacle():
    info, data = _room()
    # facing +x, 0.20 m below the wall: the left half (0..90 deg) reaches it
    args = (1.0, 1.30, 0.0)
    assert arc_explained(*args, 'left', info, data, 0.175, 0.05)
    assert not arc_explained(*args, 'right', info, data, 0.175, 0.05)
    # both: the wall is not at the front, and the right half has nothing
    assert not arc_explained(*args, 'both', info, data, 0.175, 0.05)
    # facing the wall head on, both halves and the front reach it
    assert arc_explained(1.0, 1.30, math.pi / 2, 'both', info, data, 0.175, 0.05)
    # in the open nothing explains a contact
    assert not arc_explained(1.0, 0.5, 0.0, 'left', info, data, 0.175, 0.05)


def test_contacts_survive_a_save_and_load(tmp_path):
    path = str(tmp_path / 'tactile.json')
    pts = [(1.0, -2.5, 'left', 0.9, -2.6, 0.5), (0.25, 0.5, 'both', 0.1, 0.5, 0.0)]
    save_contacts(path, 'map', pts)
    assert load_contacts(path, 'map') == pts


def test_no_contacts_from_another_frame_or_a_bad_file(tmp_path):
    path = str(tmp_path / 'tactile.json')
    save_contacts(path, 'odom', [(1.0, 2.0, 'right', 0.9, 2.0, 0.0)])
    assert load_contacts(path, 'map') == []
    assert load_contacts(str(tmp_path / 'missing.json'), 'map') == []
    (tmp_path / 'bad.json').write_text('{"frame": "map", "contacts": [[1, 2]]')
    assert load_contacts(str(tmp_path / 'bad.json'), 'map') == []
    (tmp_path / 'odd.json').write_text(
        '{"frame": "map", "contacts": [[1, 2, "up", 0, 0, 0], [1, 2, "left"],'
        ' [3, 4, "left", 3, 3.8, 1.5]]}')
    assert load_contacts(str(tmp_path / 'odd.json'), 'map') == [(3.0, 4.0, 'left', 3.0, 3.8, 1.5)]


def _node_stub(**kw):
    logs = []
    me = SimpleNamespace(res=0.05, cells={}, runs=[], pts=[], _costmap_dirty=False,
                         get_logger=lambda: SimpleNamespace(info=logs.append),
                         _publish=lambda force=False: None, _save=lambda: None, **kw)
    me._key = MethodType(BumpMap._key, me)
    me._rebuild_cells = MethodType(BumpMap._rebuild_cells, me)
    return me, logs


def test_a_contact_the_robot_drives_through_is_forgotten():
    me, logs = _node_stub(clear_r=0.06, _hist=deque([(0, 0.97, 0.02, 0.0)]))
    me.pts = [(1.0, 0.0, 'left', 0.82, 0.0, 0.0), (1.0, 0.5, 'right', 0.82, 0.5, 0.0)]
    me.runs = [[(1.0, 0.0), (1.0, 0.5)]]
    MethodType(BumpMap._forget_driven_through, me)()
    assert [c[:2] for c in me.pts] == [(1.0, 0.5)]
    assert me.runs == [[(1.0, 0.5)]]
    assert me.cells == {(20, 10): 1}
    assert me._costmap_dirty and logs


def test_nothing_is_forgotten_from_farther_or_with_clearing_off():
    pts = [(1.0, 0.0, 'left', 0.82, 0.0, 0.0)]
    for r, at in ((0.06, 0.92), (0.0, 1.0)):
        me, logs = _node_stub(clear_r=r, _hist=deque([(0, at, 0.0, 0.0)]))
        me.pts = list(pts)
        MethodType(BumpMap._forget_driven_through, me)()
        assert me.pts == pts and not logs


def test_the_costmap_has_only_the_contacts_the_map_does_not_explain():
    info, data = _room()
    m = OccupancyGrid()
    m.header.frame_id = 'map'
    m.info.width, m.info.height, m.info.resolution = 40, 40, 0.05
    m.data = data
    published = []
    me, logs = _node_stub(
        costmap_pub=SimpleNamespace(publish=published.append), static_map=m, frame='map',
        explain_tol=0.05, bumper_r=0.175, min_hits=1, disc_r=0.10, join_d=0.0, _unexplained_n=None,
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=TimeMsg)))
    me.pts = [
        (1.0, 1.48, 'both', 1.0, 1.30, math.pi / 2),     # head on into the mapped wall
        (1.127, 0.627, 'left', 1.0, 0.5, 0.0),           # in the open: a new obstacle
    ]
    MethodType(BumpMap._publish_costmap, me)()
    grid = published[0]
    assert grid.header.frame_id == 'map' and grid.info.width == 40
    assert grid.data[12 * 40 + 22] == 100 and grid.data[12 * 40 + 24] == 100
    assert grid.data[29 * 40 + 20] == -1
    assert sum(1 for v in grid.data if v == 100) == 13
    assert logs and not me._costmap_dirty
    # before localization the contacts are in odom: none of them is drawn
    me.frame = 'odom'
    MethodType(BumpMap._publish_costmap, me)()
    assert set(published[1].data) == {-1}


def test_contacts_closer_than_the_robot_is_wide_are_joined():
    from oomwoo_clean.bump_map_node import joined_cells
    # 6 cells (0.30 m) apart: joined along the line; 8 cells (0.40 m): not
    near = joined_cells([(0, 0), (6, 0)], 7.0)
    assert near == {(i, 0) for i in range(7)}
    assert joined_cells([(0, 0), (8, 0)], 7.0) == {(0, 0), (8, 0)}
    # a diagonal: the cells between are filled without gaps
    diag = joined_cells([(0, 0), (4, 3)], 7.0)
    assert (0, 0) in diag and (4, 3) in diag and len(diag) >= 5
    assert all(abs(x * 3 - y * 4) <= 4 for x, y in diag)
