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
"""A real bump_map node: restore, persistence, shutdown save and read-once parameters."""

import json
import os
import struct
import threading
import time
from types import SimpleNamespace

from nav_msgs.msg import OccupancyGrid
from oomwoo_clean import bump_map_node
from oomwoo_clean.bump_map_node import (
    BumpMap, load_contacts, map_geometry, read_contacts, save_contacts)
import pytest
import rclpy
from rclpy.parameter import Parameter
from std_srvs.srv import Trigger

GEOM = {'resolution': 0.05, 'origin_x': 0.0, 'origin_y': 0.0, 'width': 20, 'height': 20}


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
        try:
            n.destroy_node()
        except Exception:      # a test already destroyed it
            pass
    if rclpy.ok():
        rclpy.shutdown()


def _map(width=20, height=20, res=0.05, ox=0.0, oy=0.0, frame='map'):
    m = OccupancyGrid()
    m.header.frame_id = frame
    m.info.width, m.info.height, m.info.resolution = width, height, res
    m.info.origin.position.x, m.info.origin.position.y = ox, oy
    m.info.origin.orientation.w = 1.0
    data = [0] * (width * height)
    for j in range(height):
        data[j * width] = 100                   # a wall along x < 0.05 m
    m.data = data
    return m


def _cloud_xy(msg):
    n = msg.width
    vals = struct.unpack('<%df' % (3 * n), bytes(msg.data))
    return [(vals[3 * i], vals[3 * i + 1]) for i in range(n)]


def _lock_map_frame(node):
    node.frame = 'map'
    node._restore()


def test_restored_contacts_publish_nothing_until_the_map_then_skip_mapped_cells(
        node_factory, tmp_path):
    path = tmp_path / 'tactile.json'
    # (0.075, 0.5) is next to the wall on the map; (0.625, 0.5) is in the open
    save_contacts(str(path), 'map', [(0.075, 0.5, 'left'), (0.625, 0.5, 'right')], GEOM)
    node = node_factory(f'map_file:={path}', 'publish_points:=true',
                        'points_map_margin:=0.10')
    clouds = []
    node.cloud_pub = SimpleNamespace(publish=clouds.append)
    _lock_map_frame(node)
    node._publish()
    assert clouds == []                          # a restore alone must not mark the costmap
    assert node._pending and node.pts == []      # waits for the /map to confirm them
    node._on_map(_map())
    assert len(node.pts) == 2 and len(clouds) >= 1
    xy = _cloud_xy(clouds[-1])
    assert xy and all(x > 0.4 for x, _ in xy)    # the contact at the wall is left out
    assert any(abs(x - 0.625) < 0.06 and abs(y - 0.5) < 0.06 for x, y in xy)


def test_no_cloud_before_the_map_for_a_new_contact_either(node_factory):
    node = node_factory('publish_points:=true', 'points_map_margin:=0.10')
    clouds = []
    node.cloud_pub = SimpleNamespace(publish=clouds.append)
    node.frame = 'map'
    node._add(0.6, 0.5, 'both')
    assert clouds == []
    node._on_map(_map(frame='odom'))             # a /map in another frame does not count
    assert clouds == []
    node._on_map(_map())
    assert len(clouds) == 1


def test_without_a_margin_the_cloud_needs_no_map(node_factory):
    node = node_factory('publish_points:=true')
    clouds = []
    node.cloud_pub = SimpleNamespace(publish=clouds.append)
    node.frame = 'map'
    node._add(0.6, 0.5, 'both')
    assert len(clouds) == 1


def test_a_file_without_geometry_is_restored_at_once(node_factory, tmp_path):
    path = tmp_path / 'old.json'
    path.write_text(json.dumps({'frame': 'map', 'contacts': [[1.0, 2.0, 'left']]}))
    node = node_factory(f'map_file:={path}')
    _lock_map_frame(node)
    assert [p[:3] for p in node.pts] == [(1.0, 2.0, 'left')] and not node._pending


@pytest.mark.parametrize('content', [
    '{"frame": "map", "contacts": [[1, 2',                 # truncated JSON
    '[1, 2, 3]',                                           # wrong structure
    '{"frame": "map", "contacts": {"a": 1}}',
    '',
])
def test_a_corrupt_file_is_renamed_and_the_node_starts_empty(node_factory, tmp_path, content):
    path = tmp_path / 'tactile.json'
    path.write_text(content)
    (tmp_path / 'tactile.json.bad').write_text('an older one')
    node = node_factory(f'map_file:={path}')
    assert not path.exists()
    assert (tmp_path / 'tactile.json.bad').read_text() == content
    _lock_map_frame(node)
    assert node.pts == []
    # and persistence works again from the empty start
    node._add(1.0, 1.0, 'left')
    node._flush()
    assert load_contacts(str(path), 'map') == [(1.0, 1.0, 'left')]


def test_malformed_entries_are_skipped_and_counted(tmp_path):
    path = tmp_path / 'tactile.json'
    path.write_text(json.dumps({'frame': 'map', 'contacts': [
        [1, 2, 'up'], [3, 4, 'left'], [1, 2], 'x', [float('nan'), 0, 'both'],
        [5, 6, 'right', 9]]}))
    contacts, geometry, skipped = read_contacts(str(path), 'map')
    assert contacts == [(3.0, 4.0, 'left')] and geometry is None and skipped == 5


@pytest.mark.parametrize('saved,keeps', [
    (dict(GEOM), True),
    (dict(GEOM, origin_x=0.02), True),            # within half a cell
    (dict(GEOM, origin_y=-0.04), False),          # more than half a cell off
    (dict(GEOM, width=30), False),
    (dict(GEOM, height=19), False),
    (dict(GEOM, resolution=0.1), False),
])
def test_contacts_of_another_map_are_dropped(node_factory, tmp_path, saved, keeps):
    path = tmp_path / 'tactile.json'
    save_contacts(str(path), 'map', [(0.6, 0.5, 'left')], saved)
    node = node_factory(f'map_file:={path}')
    _lock_map_frame(node)
    node._on_map(_map())
    assert len(node.pts) == (1 if keeps else 0) and node._pending == []
    node._add(0.7, 0.5, 'both')                   # new contacts are recorded either way
    assert len(node.pts) == (2 if keeps else 1)


def test_a_map_that_arrived_first_settles_the_contacts_at_the_frame_lock(
        node_factory, tmp_path):
    path = tmp_path / 'tactile.json'
    save_contacts(str(path), 'map', [(0.6, 0.5, 'left')], GEOM)
    node = node_factory(f'map_file:={path}')
    node._on_map(_map())
    _lock_map_frame(node)
    assert len(node.pts) == 1 and node._pending == []


def test_contacts_are_saved_with_the_map_geometry_and_not_per_contact(
        node_factory, tmp_path):
    path = tmp_path / 'tactile.json'
    node = node_factory(f'map_file:={path}')
    node.frame = 'map'
    node._on_map(_map())
    node._add(0.6, 0.5, 'left')
    assert not path.exists()                      # the 20 Hz path does not write
    node._flush()
    data = json.loads(path.read_text())
    assert data['map'] == map_geometry(_map().info) and len(data['contacts']) == 1
    assert [f.name for f in tmp_path.iterdir()] == ['tactile.json']      # no .tmp left
    mtime = path.stat().st_mtime_ns
    node._flush()                                  # nothing changed: nothing written
    assert path.stat().st_mtime_ns == mtime


def test_contacts_still_pending_survive_a_save(node_factory, tmp_path):
    path = tmp_path / 'tactile.json'
    save_contacts(str(path), 'map', [(0.6, 0.5, 'left')], GEOM)
    node = node_factory(f'map_file:={path}')
    _lock_map_frame(node)                         # pending: no /map yet
    node._add(0.7, 0.5, 'both')
    node._flush()
    assert len(load_contacts(str(path), 'map')) == 2
    assert read_contacts(str(path), 'map')[1] == GEOM


def test_contacts_survive_destroy_node_and_load_into_a_new_node(node_factory, tmp_path):
    path = tmp_path / 'sub' / 'tactile.json'
    node = node_factory(f'map_file:={path}')
    node.frame = 'map'
    now = node.get_clock().now()
    node._hist.append((now, 1.0, 2.0, 0.0))
    assert node._register('both', now)
    assert not path.exists()                      # only marked dirty so far
    node.destroy_node()                           # what a SIGINT ends in
    saved = load_contacts(str(path), 'map')
    assert len(saved) == 1 and abs(saved[0][0] - 1.18) < 1e-3
    rclpy.shutdown()
    node2 = node_factory(f'map_file:={path}')
    _lock_map_frame(node2)
    assert len(node2.pts) == 1


def test_main_saves_on_an_external_shutdown(tmp_path, monkeypatch):
    path = tmp_path / 'tactile.json'

    seeded = threading.Event()

    class Seeded(BumpMap):
        def __init__(self):
            super().__init__()
            self.frame = 'map'
            self._add(1.0, 2.0, 'left')
            seeded.set()

    monkeypatch.setattr(bump_map_node, 'BumpMap', Seeded)
    th = threading.Thread(
        target=bump_map_node.main,
        args=(['--ros-args', '-p', f'map_file:={path}'],), daemon=True)
    th.start()
    assert seeded.wait(30)                        # the node is built and spinning
    assert not path.exists()                      # inside the 2 s save timer
    rclpy.shutdown()                              # as SIGINT does
    th.join(10)
    assert not th.is_alive()
    assert load_contacts(str(path), 'map') == [(1.0, 2.0, 'left')]


def test_map_file_expands_home_and_makes_its_directory(node_factory, tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    node = node_factory('map_file:=~/maps/new/tactile.json')
    assert node.map_file == str(tmp_path / 'maps' / 'new' / 'tactile.json')
    assert (tmp_path / 'maps' / 'new').is_dir()


def test_an_unusable_directory_switches_persistence_off(node_factory, tmp_path):
    blocker = tmp_path / 'file'
    blocker.write_text('x')
    node = node_factory(f'map_file:={blocker}/sub/tactile.json')
    assert node.map_file == ''
    node.frame = 'map'
    node._add(1.0, 1.0, 'left')
    assert node._dirty is False                   # nothing to retry or complain about
    node._flush()


def test_read_once_parameters_are_rejected_at_runtime(node_factory, tmp_path):
    path = tmp_path / 'tactile.json'
    node = node_factory(f'map_file:={path}', 'publish_points:=true',
                        'points_map_margin:=0.1')
    for name, value in (('publish_points', False), ('points_map_margin', 0.0),
                        ('map_file', str(tmp_path / 'other.json'))):
        res = node.set_parameters([Parameter(name, value=value)])[0]
        assert not res.successful and name in res.reason
        assert node.get_parameter(name).value != value
    # the live ones still change
    res = node.set_parameters([Parameter('points_disc_radius', value=0.2),
                               Parameter('contact_radius', value=0.15)])
    assert all(r.successful for r in res)
    assert node.disc_r == 0.2 and node.radius == 0.15
    # setting a read-once parameter to what it already is changes nothing
    assert node.set_parameters([Parameter('publish_points', value=True)])[0].successful


def test_the_save_timer_writes_the_file_by_itself(node_factory, tmp_path, monkeypatch):
    # the only save left after a SIGKILL: no _flush() and no destroy_node() here
    monkeypatch.setattr(bump_map_node, 'SAVE_PERIOD_SEC', 0.1)
    path = tmp_path / 'tactile.json'
    node = node_factory(f'map_file:={path}')
    node.frame = 'map'
    node._add(1.0, 2.0, 'left')
    deadline = time.monotonic() + 10.0
    while not path.exists() and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.05)
    assert load_contacts(str(path), 'map') == [(1.0, 2.0, 'left')]
    assert node._dirty is False


def test_a_map_in_another_frame_does_not_set_the_geometry(node_factory, tmp_path):
    node = node_factory(f'map_file:={tmp_path / "tactile.json"}')
    node.frame = 'map'
    node._on_map(_map(frame='odom'))
    assert node._map_geom is None
    node._on_map(_map())
    assert node._map_geom == GEOM


def _write(path, text):
    path.write_text(text)
    return str(path)


def test_a_dict_entry_in_the_contacts_is_skipped_not_fatal(node_factory, tmp_path):
    path = _write(tmp_path / 'dict.json', json.dumps(
        {'frame': 'map', 'contacts': [{'x': 1, 'y': 2, 's': 'left'}, [1.0, 2.0, 'left']]}))
    assert read_contacts(path, 'map') == ([(1.0, 2.0, 'left')], None, 1)
    node = node_factory(f'map_file:={path}')
    _lock_map_frame(node)
    assert node.pts == [(1.0, 2.0, 'left')]


def test_a_huge_map_size_in_the_file_is_not_fatal(node_factory, tmp_path):
    path = _write(tmp_path / 'inf.json',
                  '{"frame": "map", "contacts": [[1, 2, "left"]], "map": {"resolution": 0.05,'
                  ' "origin_x": 0, "origin_y": 0, "width": 1e400, "height": 20}}')
    assert read_contacts(path, 'map') == ([(1.0, 2.0, 'left')], None, 0)
    node = node_factory(f'map_file:={path}')
    assert node.map_file == path


def test_an_unparsable_geometry_in_a_file_does_not_stop_the_node(node_factory, tmp_path,
                                                                 monkeypatch):
    # whatever read_contacts raises about the structure, the file is moved aside
    path = tmp_path / 'odd.json'
    path.write_text('{}')

    def boom(*_):
        raise OverflowError('too big')
    monkeypatch.setattr(bump_map_node, 'read_contacts', boom)
    node = node_factory(f'map_file:={path}')
    assert node.map_file == str(path)
    assert not path.exists() and (tmp_path / 'odd.json.bad').exists()


def test_learning_the_geometry_corrects_a_file_saved_without_it(node_factory, tmp_path):
    path = tmp_path / 'tactile.json'
    node = node_factory(f'map_file:={path}')
    node.frame = 'map'
    node._add(1.0, 1.0, 'left')
    node._flush()                                  # the timer fires before the first /map
    assert read_contacts(str(path), 'map')[1] is None
    node._on_map(_map())
    node._flush()
    assert read_contacts(str(path), 'map')[1] == GEOM


def test_another_maps_contacts_are_moved_aside_and_the_file_follows_the_new_map(
        node_factory, tmp_path):
    path = tmp_path / 'tactile.json'
    save_contacts(str(path), 'map', [(0.6, 0.5, 'left')], GEOM)
    node = node_factory(f'map_file:={path}')
    _lock_map_frame(node)
    node._add(0.7, 0.5, 'both')
    node._flush()                                  # before the /map: still in GEOM's file
    node._on_map(_map(width=30))                   # this run's map is another one
    assert node._pending == [] and node._dirty
    node._flush()
    geom2 = dict(GEOM, width=30)
    assert read_contacts(str(path), 'map')[1:] == (geom2, 0)
    assert load_contacts(str(path), 'map') == [(0.7, 0.5, 'both')]
    aside = tmp_path / 'tactile.json.other-map'    # the other map's contacts are kept
    assert len(load_contacts(str(aside), 'map')) == 2
    # a run on the first map restores nothing of the second map's contact
    node.destroy_node()
    rclpy.shutdown()
    node2 = node_factory(f'map_file:={aside}')
    _lock_map_frame(node2)
    node2._on_map(_map())
    assert len(node2.pts) == 2


def test_an_unreadable_file_is_not_overwritten(node_factory, tmp_path):
    path = tmp_path / 'tactile.json'
    save_contacts(str(path), 'map', [(1.0, 1.0, 'left')], GEOM)
    path.chmod(0)
    try:
        if os.access(path, os.R_OK):
            pytest.skip('permissions are not enforced here (root)')
        node = node_factory(f'map_file:={path}')
        assert node.map_file == ''
        node.frame = 'map'
        node._add(3.0, 3.0, 'both')
        assert node._dirty is False
        node._flush()
    finally:
        path.chmod(0o600)
    assert load_contacts(str(path), 'map') == [(1.0, 1.0, 'left')]


def test_a_directory_as_map_file_switches_persistence_off(node_factory, tmp_path):
    path = tmp_path / 'adir'
    path.mkdir()
    node = node_factory(f'map_file:={path}')
    assert node.map_file == ''
    node.frame = 'map'
    node._add(1.0, 1.0, 'left')
    node._flush()
    assert node._dirty is False and sorted(os.listdir(tmp_path)) == ['adir']


def test_forget_drops_the_contacts_from_the_map_the_cloud_and_the_file(node_factory, tmp_path):
    path = tmp_path / 'tactile.json'
    node = node_factory(f'map_file:={path}', 'publish_points:=true')
    grids, clouds = [], []
    node.grid_pub = SimpleNamespace(publish=grids.append)
    node.cloud_pub = SimpleNamespace(publish=clouds.append)
    node.frame = 'map'
    node._add(0.6, 0.5, 'both')
    node._flush()
    assert clouds[-1].width > 0 and max(grids[-1].data) == 100
    assert len(load_contacts(str(path), 'map')) == 1
    answer = node._on_forget(None, Trigger.Response())
    assert answer.success and answer.message == '1 contacts forgotten'
    assert clouds[-1].width == 0 and max(grids[-1].data) == -1
    node._flush()
    assert load_contacts(str(path), 'map') == []
    # the next touch is marked again
    node._add(0.6, 0.5, 'both')
    assert clouds[-1].width > 0 and max(grids[-1].data) == 100
    assert not node._on_forget(None, Trigger.Response()).message.startswith('0')
    assert not node._on_forget(None, Trigger.Response()).success
