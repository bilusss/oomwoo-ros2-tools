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
"""The bump map's point cloud for a Nav2 ObstacleLayer: occupied cells grown to discs."""

import struct
from types import SimpleNamespace

from oomwoo_clean.bump_map_node import disc_cells, explained_by_map, pack_xyz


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


def test_points_pack_as_little_endian_float32_xyz():
    data = pack_xyz([(1.25, -0.5, 0.05), (0.0, 2.0, 0.05)])
    assert len(data) == 24
    xyz = struct.unpack('<6f', data)
    assert abs(xyz[0] - 1.25) < 1e-6 and abs(xyz[1] + 0.5) < 1e-6
    assert abs(xyz[4] - 2.0) < 1e-6 and abs(xyz[5] - 0.05) < 1e-6


def _map(width=10, height=10):
    info = SimpleNamespace(width=width, height=height, resolution=0.05, origin=SimpleNamespace(
        position=SimpleNamespace(x=0.0, y=0.0)))
    data = [0] * (width * height)
    data[5 * width + 0] = 100                  # an obstacle cell at (0.025, 0.275)
    return info, data


def test_a_contact_next_to_a_map_obstacle_is_explained():
    info, data = _map()
    assert explained_by_map(0.125, 0.275, info, data, 0.10)       # 2 cells away
    assert not explained_by_map(0.325, 0.275, info, data, 0.10)   # 6 cells away
    assert not explained_by_map(5.0, 5.0, info, data, 0.10)       # off the map


def test_unknown_space_explains_a_contact_too():
    info, data = _map()
    data[5 * 10 + 9] = -1
    assert explained_by_map(0.425, 0.275, info, data, 0.05)


def test_contacts_survive_a_save_and_load(tmp_path):
    from oomwoo_clean.bump_map_node import load_contacts, save_contacts
    path = str(tmp_path / 'tactile.json')
    save_contacts(path, 'map', [(1.0, -2.5, 'left'), (0.25, 0.5, 'both')])
    assert load_contacts(path, 'map') == [(1.0, -2.5, 'left'), (0.25, 0.5, 'both')]


def test_no_contacts_from_another_frame_or_a_bad_file(tmp_path):
    from oomwoo_clean.bump_map_node import load_contacts, save_contacts
    path = str(tmp_path / 'tactile.json')
    save_contacts(path, 'odom', [(1.0, 2.0, 'right')])
    assert load_contacts(path, 'map') == []
    assert load_contacts(str(tmp_path / 'missing.json'), 'map') == []
    (tmp_path / 'bad.json').write_text('{"frame": "map", "contacts": [[1, 2]]')
    assert load_contacts(str(tmp_path / 'bad.json'), 'map') == []
    (tmp_path / 'odd.json').write_text(
        '{"frame": "map", "contacts": [[1, 2, "up"], [3, 4, "left"]]}')
    assert load_contacts(str(tmp_path / 'odd.json'), 'map') == [(3.0, 4.0, 'left')]
