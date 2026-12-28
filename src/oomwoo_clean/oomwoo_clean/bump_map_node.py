#!/usr/bin/env python3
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
"""
Tactile "bump" obstacle map from the two bumper switches.

The LiDAR/SLAM map is a LOCALIZATION map: couch skirts, bed valances and curtains
look solid to LiDAR/cameras but a vacuum should push under/through them. Only a
physical contact proves something is truly solid. This node builds that second,
tactile layer -- the real keep-out map -- from the bumpers alone.

The real bumper is TWO switches (left half, right half of the front arc), so a
bump gives left/right/both -- not an exact angle. On each fresh bump this node:
  * looks up the robot pose in `map`, or `odom` until localization comes up and
    then promotes to `map`, rebasing what it captured (pure-bumper stays odom);
  * places the contact along the APPROACH direction (a diff-drive moves along
    its heading, taken from a short pose history) at contact_radius, biased
    toward the side that fired -- more principled than a fixed per-half angle;
  * accumulates it into a sparse occupancy grid -> /bump_map (latched); a cell
    counts hits so repeated contacts reinforce a wall and a one-off stays faint;
  * connects consecutive contacts into wall segments -> /bump_map/walls, but
    starts a NEW segment when the sides alternate left<->right (the wall ended)
    or the gap is too big -- same-side or a `both` continues the run;
  * publishes a /bump_event (oomwoo_msgs/BumpEvent): contact, robot, approach,
    heading, side -- the seam where richer optical-interrupter bumpers (per-side
    depress amount + rate -> exact contact angle) plug in later;
  * with publish_points, publishes the occupied cells as /bump_map/points
    (sensor_msgs/PointCloud2, latched), each grown to a disc of
    points_disc_radius (0: just the cell), for a marking-only Nav2
    ObstacleLayer: the planners then route around what the bumpers found.
    points_map_margin > 0 leaves out contacts that close to an obstacle (or
    unknown space) on /map: a costmap with a static layer has those already, so
    nothing is published before the first /map in the contacts' frame arrives;
  * with map_file set, keeps the contacts across runs: it loads them once it
    maps in target_frame, marks the file for saving after every new contact
    there and writes it every 2 s and at shutdown, so the next cleaning of the
    same map starts knowing what the last one touched. The file also holds the
    geometry of the /map the contacts were recorded against; contacts restored
    from a file with geometry wait for the first /map in target_frame and are
    dropped, with one warning, if that /map differs (another map). A file that
    does not parse is renamed to <file>.bad and the map starts empty;
  * ~/forget (std_srvs/Trigger) drops every contact, the saved ones too, for a
    robot that its own marks have closed in.

Values are ROS parameters; the launch seeds them from `kaia set bump_map.*`.
Live (set at runtime): contact_radius, contact_offset_deg, max_segment_gap,
occupied_min_hits, refractory_sec, approach_dt, bumper_fresh_sec and
points_disc_radius. A smaller points_disc_radius does not remove marks already
in the costmap: the ObstacleLayer never clears them. publish_points,
points_map_margin and map_file are read once and a runtime change is rejected;
every other parameter is read at startup only.
"""

from collections import deque
import json
import math
import os
import struct

from geometry_msgs.msg import Point

from nav_msgs.msg import OccupancyGrid

from oomwoo_msgs.msg import BumpEvent

from rcl_interfaces.msg import SetParametersResult

import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)
from rclpy.time import Time

from ros_gz_interfaces.msg import Contacts

from sensor_msgs.msg import PointCloud2, PointField

from std_msgs.msg import ColorRGBA

from std_srvs.srv import Trigger

from tf2_ros import Buffer, TransformException, TransformListener

from visualization_msgs.msg import Marker, MarkerArray

SIDE_CODE = {'both': BumpEvent.SIDE_BOTH,
             'left': BumpEvent.SIDE_LEFT,
             'right': BumpEvent.SIDE_RIGHT}
SAVE_PERIOD_SEC = 2.0
SIDE_COLOR = {'both': (1.0, 0.9, 0.1), 'left': (0.2, 0.4, 1.0),
              'right': (0.2, 0.9, 0.3)}


def latched_qos() -> QoSProfile:
    return QoSProfile(
        depth=1, history=QoSHistoryPolicy.KEEP_LAST,
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)


def explained_by_map(x, y, info, data, margin) -> bool:
    """
    Return True if (x, y) lies within margin of an occupied or unknown map cell.

    info and data are an OccupancyGrid's (unrotated); a point off the map is
    not explained.
    """
    res = info.resolution
    mx = int(math.floor((x - info.origin.position.x) / res))
    my = int(math.floor((y - info.origin.position.y) / res))
    if not (0 <= mx < info.width and 0 <= my < info.height):
        return False
    r = int(round(margin / res))
    for j in range(max(0, my - r), min(info.height, my + r + 1)):
        for i in range(max(0, mx - r), min(info.width, mx + r + 1)):
            if (i - mx) ** 2 + (j - my) ** 2 > r * r:
                continue
            v = data[j * info.width + i]
            if v < 0 or v >= 50:
                return True
    return False


def pack_xyz(points) -> bytes:
    """Pack [(x, y, z), ...] as little-endian float32 triples (PointCloud2 data)."""
    return b''.join(struct.pack('<fff', x, y, z) for x, y, z in points)


def disc_cells(cells, min_hits, radius):
    """
    Return the occupied cells grown to discs, sorted.

    cells maps (ix, iy) to a hit count; a cell counts as occupied from
    min_hits on. radius is in cells (0: just the occupied cells).
    """
    out = set()
    for (ix, iy), hits in cells.items():
        if hits < min_hits:
            continue
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                if dx * dx + dy * dy <= radius * radius:
                    out.add((ix + dx, iy + dy))
    return sorted(out)


class CorruptFile(ValueError):
    """The contacts file is there but is not a contacts file."""


def map_geometry(info) -> dict:
    """Return the geometry of an OccupancyGrid's info, as saved with the contacts."""
    return {'resolution': float(info.resolution),
            'origin_x': float(info.origin.position.x),
            'origin_y': float(info.origin.position.y),
            'width': int(info.width), 'height': int(info.height)}


def same_geometry(saved, current) -> bool:
    """Return True if the two map geometries are the same map (origin within half a cell)."""
    res = current['resolution']
    return (math.isclose(saved['resolution'], res, rel_tol=1e-4)
            and saved['width'] == current['width']
            and saved['height'] == current['height']
            and abs(saved['origin_x'] - current['origin_x']) <= 0.5 * res
            and abs(saved['origin_y'] - current['origin_y']) <= 0.5 * res)


def _parse_geometry(raw):
    """Return the saved map geometry, or None when absent or unusable."""
    try:
        g = {'resolution': float(raw['resolution']),
             'origin_x': float(raw['origin_x']), 'origin_y': float(raw['origin_y']),
             'width': int(raw['width']), 'height': int(raw['height'])}
    except (KeyError, ValueError, TypeError, OverflowError):
        return None
    ok = all(math.isfinite(g[k]) for k in ('resolution', 'origin_x', 'origin_y'))
    return g if ok and g['resolution'] > 0.0 else None


def read_contacts(path, frame):
    """
    Return (contacts, geometry, skipped) saved in path for frame.

    contacts is [(x, y, side), ...]; geometry the saved map geometry or None
    (files from before it was saved); skipped the number of malformed entries
    left out. A missing file or one saved in another frame gives no contacts.
    Raises CorruptFile when the file does not parse or has the wrong structure
    and OSError when it cannot be read.
    """
    try:
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        return [], None, 0
    except ValueError as err:       # JSONDecodeError, bad UTF-8
        raise CorruptFile(str(err)) from err
    if not isinstance(data, dict) or not isinstance(data.get('frame'), str):
        raise CorruptFile('not a contacts file')
    contacts = data.get('contacts', [])
    if not isinstance(contacts, list):
        raise CorruptFile('contacts is not a list')
    if data['frame'] != frame:
        return [], None, 0
    out, skipped = [], 0
    for c in contacts:
        # one bad entry costs that entry, not the file
        try:
            if (not isinstance(c, (list, tuple)) or len(c) != 3
                    or not isinstance(c[2], str) or c[2] not in SIDE_CODE):
                raise ValueError
            x, y = float(c[0]), float(c[1])
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError
        except (ValueError, TypeError, KeyError, IndexError, OverflowError):
            skipped += 1
            continue
        out.append((x, y, c[2]))
    return out, _parse_geometry(data.get('map')), skipped


def load_contacts(path, frame):
    """
    Return the [(x, y, side), ...] contacts saved in path for frame.

    A missing, unreadable or malformed file, or one saved in another frame,
    gives no contacts: the map then starts empty, as without a file.
    """
    try:
        return read_contacts(path, frame)[0]
    except (OSError, CorruptFile):
        return []


def save_contacts(path, frame, pts, geometry=None) -> None:
    """
    Write the contacts to path atomically (a reader never sees half a file).

    The data goes to a temp file in the same directory, is flushed to disk and
    then renamed over path. geometry is the map's (see map_geometry), if known.
    """
    tmp = f'{path}.tmp'
    data = {'frame': frame,
            'contacts': [[round(x, 4), round(y, 4), side] for x, y, side in pts]}
    if geometry is not None:
        data['map'] = geometry
    try:
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(data, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def yaw_from_quat(q) -> float:
    # planar (z) yaw from a quaternion
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class BumpMap(Node):

    def __init__(self) -> None:
        super().__init__('bump_map')
        self.target_frame = self.declare_parameter('target_frame', 'map').value
        self.odom_frame = self.declare_parameter('odom_frame', 'odom').value
        self.base_frame = self.declare_parameter(
            'base_frame', 'base_footprint').value
        self.radius = self.declare_parameter('contact_radius', 0.18).value
        self.side_deg = self.declare_parameter('contact_offset_deg', 45.0).value
        self.res = self.declare_parameter('resolution', 0.05).value
        self.min_hits = self.declare_parameter('occupied_min_hits', 1).value
        self.max_gap = self.declare_parameter('max_segment_gap', 1.0).value
        self.refractory = self.declare_parameter('refractory_sec', 0.8).value
        self.approach_dt = self.declare_parameter('approach_dt', 0.5).value
        self.hist_secs = self.declare_parameter('history_sec', 1.5).value
        fresh = self.declare_parameter('bumper_fresh_sec', 0.3).value
        self.fresh = Duration(seconds=fresh)
        hz = self.declare_parameter('control_hz', 20.0).value
        pub_hz = self.declare_parameter('publish_hz', 2.0).value
        # /bump_map/points (off unless publish_points): every contact grown to
        # a disc of points_disc_radius, which the costmap's own inflation then
        # grows further (by the robot's radius at least, so a larger disc soon
        # closes doorways); contacts within points_map_margin of an obstacle or
        # unknown space on /map are left out (0 = keep all, no /map needed)
        self.points_on = self.declare_parameter('publish_points', False).value
        self.disc_r = self.declare_parameter('points_disc_radius', 0.0).value
        self.map_margin = self.declare_parameter('points_map_margin', 0.0).value
        self.static_map = None
        # map_file: contacts persist across runs (in target_frame only; '' = off)
        self._map_file_param = self.declare_parameter('map_file', '').value
        self.map_file = ''
        self._saved = []             # loaded contacts, restored once we map in target_frame
        self._saved_geom = None      # geometry of the /map they were recorded against
        self._pending = []           # restored, waiting for the first /map to confirm
        self._map_geom = None        # geometry of the /map in target_frame, once seen
        self._dirty = False          # contacts changed since the last save
        self._setup_map_file()

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.grid_pub = self.create_publisher(
            OccupancyGrid, 'bump_map', latched_qos())
        self.marker_pub = self.create_publisher(
            MarkerArray, 'bump_map/walls', latched_qos())
        self.cloud_pub = None
        if self.points_on:
            self.cloud_pub = self.create_publisher(
                PointCloud2, 'bump_map/points', latched_qos())
        if (self.cloud_pub is not None and self.map_margin > 0.0) or self.map_file:
            self.create_subscription(
                OccupancyGrid, 'map', self._on_map, latched_qos())
        self.event_pub = self.create_publisher(BumpEvent, 'bump_event', 10)
        self.create_service(Trigger, '~/forget', self._on_forget)
        self.create_subscription(
            Contacts, 'bumper_left/contact', self._left_cb, 10)
        self.create_subscription(
            Contacts, 'bumper_right/contact', self._right_cb, 10)

        self._left_t = None
        self._right_t = None
        self._last_bump = self.get_clock().now()
        self._last_side = None
        self._hist = deque()         # (stamp, x, y, yaw) in self.frame
        self.frame = None            # locked target frame (map or odom)
        self.cells = {}              # (ix, iy) -> hit count
        self.runs = []               # wall polylines [[(x, y), ...], ...]
        self.pts = []                # contact points [(x, y, side), ...]

        self.create_timer(1.0 / hz, self._tick)
        self.create_timer(1.0 / max(pub_hz, 1e-3), self._publish)
        self.create_timer(SAVE_PERIOD_SEC, self._flush)
        self.add_on_set_parameters_callback(self._on_params)
        self.get_logger().info(
            'bump_map: building the tactile obstacle map from bumper contacts')

    def _setup_map_file(self) -> None:
        """Expand map_file, make its directory and load it; on a failure persistence is off."""
        raw = self._map_file_param
        if not raw:
            return
        path = os.path.abspath(os.path.expanduser(raw))
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
        except OSError as err:
            self.get_logger().error(
                'bump_map: cannot create the directory of map_file %s: %s; '
                'contacts will not be kept' % (path, err))
            return
        self.map_file = path
        try:
            self._saved, self._saved_geom, skipped = read_contacts(
                path, self.target_frame)
        except (CorruptFile, KeyError, IndexError, OverflowError, TypeError) as err:
            # whatever is in the way is moved aside, never overwritten
            moved = self._move_aside(path, '.bad')
            self.get_logger().warn(
                'bump_map: %s is not a contacts file (%r), %s; starting empty'
                % (path, err, moved))
            return
        except OSError as err:
            # an unreadable file (or a directory) may hold contacts we cannot
            # see: leave it alone and keep nothing instead of replacing it
            self.map_file = ''
            self.get_logger().error(
                'bump_map: cannot read %s: %s; contacts will not be kept'
                % (path, err))
            return
        if skipped:
            self.get_logger().warn(
                'bump_map: skipped %d malformed contacts in %s' % (skipped, path))

    def _move_aside(self, path, suffix) -> str:
        """Rename path to path + suffix; return a few words for the log."""
        aside = path + suffix
        try:
            os.replace(path, aside)
            return 'moved to %s' % aside
        except OSError as err:
            return 'and could not be moved aside: %s' % err

    def _on_params(self, params) -> SetParametersResult:
        # these are read once at startup: a runtime change would be ignored
        current = {'publish_points': self.points_on,
                   'points_map_margin': self.map_margin,
                   'map_file': self._map_file_param}
        for p in params:
            if p.name in current and p.value != current[p.name]:
                return SetParametersResult(
                    successful=False,
                    reason='%s is read once at startup; restart bump_map' % p.name)
        for p in params:
            if p.name == 'contact_radius':
                self.radius = p.value
            elif p.name == 'contact_offset_deg':
                self.side_deg = p.value
            elif p.name == 'max_segment_gap':
                self.max_gap = p.value
            elif p.name == 'occupied_min_hits':
                self.min_hits = p.value
            elif p.name == 'refractory_sec':
                self.refractory = p.value
            elif p.name == 'approach_dt':
                self.approach_dt = p.value
            elif p.name == 'bumper_fresh_sec':
                self.fresh = Duration(seconds=p.value)
            elif p.name == 'points_disc_radius':
                self.disc_r = p.value
        return SetParametersResult(successful=True)

    def _on_map(self, msg: OccupancyGrid) -> None:
        self.static_map = msg
        if msg.header.frame_id == self.target_frame:
            geom = map_geometry(msg.info)
            changed = geom != self._map_geom
            waited = bool(self._pending)    # settled below: the file is right or moved
            self._map_geom = geom
            self._settle_pending()
            if changed and not waited and self.frame == self.target_frame and self.pts:
                # contacts saved before this /map (or against another) carry no
                # geometry, or the wrong one: write the file again with this map's
                self._dirty = self._dirty or bool(self.map_file)
        self._publish()

    def _left_cb(self, msg: Contacts) -> None:
        if msg.contacts:
            self._left_t = self.get_clock().now()

    def _right_cb(self, msg: Contacts) -> None:
        if msg.contacts:
            self._right_t = self.get_clock().now()

    def _pressed(self, stamp, now) -> bool:
        return stamp is not None and (now - stamp) < self.fresh

    def _resolve_frame(self):
        # Lock to map if localization is already up, else odom so the
        # pure-bumper (no-map) mode works right away. If we start on odom and
        # the map appears later, _maybe_upgrade() promotes us and rebases what
        # we captured -- so no fixed timeout is needed.
        if self.frame is not None:
            return self.frame
        for f in (self.target_frame, self.odom_frame):
            if self.tf_buffer.can_transform(f, self.base_frame, Time()):
                self.frame = f
                self.get_logger().info('bump_map: mapping in frame [%s]' % f)
                self._restore()
                return f
        return None

    def _restore(self) -> None:
        # the saved contacts are in target_frame: add them once we map there
        if self.frame != self.target_frame or not self._saved:
            return
        self._pending, self._saved = self._saved, []
        if self._saved_geom is None:       # an old file: nothing to check
            self._accept_pending()
        else:
            self._settle_pending()

    def _settle_pending(self) -> None:
        # contacts with a saved map geometry wait for the first /map in
        # target_frame: they belong to the map they were recorded against
        if not self._pending or self._saved_geom is None or self._map_geom is None:
            return
        if same_geometry(self._saved_geom, self._map_geom):
            self._accept_pending()
            return
        self.get_logger().warn(
            'bump_map: the map differs from the one the %d contacts in %s were '
            'recorded against; dropping them, the file is moved aside: %s'
            % (len(self._pending), self.map_file, self._move_aside(
                self.map_file, '.other-map') if self.map_file else ''))
        self._pending = []
        self._dirty = bool(self.map_file)      # write this run's file for this map

    def _accept_pending(self) -> None:
        for (x, y, side) in self._pending:
            key = (int(math.floor(x / self.res)), int(math.floor(y / self.res)))
            self.cells[key] = self.cells.get(key, 0) + 1
            self.pts.append((x, y, side))
        self.get_logger().info(
            'bump_map: %d contacts from %s' % (len(self._pending), self.map_file))
        self._pending = []
        self._publish()

    def _maybe_upgrade(self) -> None:
        # Promote odom -> map the instant localization comes up, rebasing every
        # contact captured so far into map so the artifacts stop riding a
        # drifting map->odom. No timeout: we switch when the map TF appears
        # (in practice before you drive -- you wait for the map to load).
        if self.frame != self.odom_frame:
            return
        if self.odom_frame == self.target_frame:
            return
        if not self.tf_buffer.can_transform(
                self.target_frame, self.base_frame, Time()):
            return
        try:
            tr = self.tf_buffer.lookup_transform(
                self.target_frame, self.odom_frame, Time())
        except TransformException:
            return
        tx = tr.transform.translation.x
        ty = tr.transform.translation.y
        yaw = yaw_from_quat(tr.transform.rotation)
        c, s = math.cos(yaw), math.sin(yaw)

        def xf(x, y):
            return (tx + c * x - s * y, ty + s * x + c * y)
        self.pts = [(*xf(x, y), side) for (x, y, side) in self.pts]
        self.runs = [[xf(x, y) for (x, y) in run] for run in self.runs]
        self.cells = {}
        for (x, y, _side) in self.pts:
            key = (int(math.floor(x / self.res)),
                   int(math.floor(y / self.res)))
            self.cells[key] = self.cells.get(key, 0) + 1
        self._hist.clear()
        self.frame = self.target_frame
        self.get_logger().info(
            'bump_map: localization up -- rebased %d contacts into [%s]'
            % (len(self.pts), self.frame))
        self._dirty = self._dirty or bool(self.map_file and self.pts)
        self._restore()

    def _lookup(self, frame):
        try:
            tr = self.tf_buffer.lookup_transform(frame, self.base_frame, Time())
        except TransformException as err:
            self.get_logger().warn(
                'bump_map: TF lookup failed: %s' % err,
                throttle_duration_sec=5.0)
            return None
        return (tr.transform.translation.x, tr.transform.translation.y,
                yaw_from_quat(tr.transform.rotation))

    def _tick(self) -> None:
        now = self.get_clock().now()
        self._sample_pose(now)     # keep the approach history, lock frame early
        self._maybe_upgrade()      # promote odom -> map once localization is up
        left = self._pressed(self._left_t, now)
        right = self._pressed(self._right_t, now)
        if not (left or right):
            return
        # one registration per physical bump (the switch fires while held)
        if (now - self._last_bump) < Duration(seconds=self.refractory):
            return
        side = 'both' if left and right else ('left' if left else 'right')
        if self._register(side, now):
            self._last_bump = now
            self._last_side = side

    def _sample_pose(self, now) -> None:
        frame = self._resolve_frame()
        if frame is None:
            return
        pose = self._lookup(frame)
        if pose is None:
            return
        self._hist.append((now, pose[0], pose[1], pose[2]))
        # prune by AGE (now - sample >= 0); (now - hist_secs) would go negative
        # -- and rclpy raises -- while sim time < hist_secs.
        hist = Duration(seconds=self.hist_secs)
        while self._hist and (now - self._hist[0][0]) > hist:
            self._hist.popleft()

    def _register(self, side, now) -> bool:
        if not self._hist:
            return False
        _, rx, ry, rth = self._hist[-1]              # robot pose at the bump
        ax, ay = rx, ry                              # approach pose (a bit ago)
        approach = Duration(seconds=self.approach_dt)   # age, not (now - dt)
        for (t, hx, hy, _h) in self._hist:
            if (now - t) <= approach:
                ax, ay = hx, hy
                break
        # approach direction: actual motion if we moved, else the heading
        dx, dy = rx - ax, ry - ay
        adir = math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-3 else rth
        # place the contact along the approach, biased to the side that fired
        phi = math.radians(self.side_deg) * (
            1.0 if side == 'left' else -1.0 if side == 'right' else 0.0)
        cx = rx + self.radius * math.cos(adir + phi)
        cy = ry + self.radius * math.sin(adir + phi)
        self._add(cx, cy, side)
        self._publish_event(now, cx, cy, rx, ry, ax, ay, rth, side)
        return True

    def _add(self, x, y, side) -> None:
        key = (int(math.floor(x / self.res)), int(math.floor(y / self.res)))
        self.cells[key] = self.cells.get(key, 0) + 1
        self.pts.append((x, y, side))
        # continue the current wall run unless the sides alternate left<->right
        # (a two-switch "the wall ended" signal) or the gap is too big.
        cont = bool(self.runs and self.runs[-1])
        if cont:
            px, py = self.runs[-1][-1]
            if math.hypot(x - px, y - py) > self.max_gap:
                cont = False
            elif {self._last_side, side} == {'left', 'right'}:
                cont = False
        if cont:
            self.runs[-1].append((x, y))
        else:
            self.runs.append([(x, y)])
        self._publish()
        if self.map_file and self.frame == self.target_frame:
            self._dirty = True       # written by _flush, not in this 20 Hz path

    def _on_forget(self, _request, response):
        """
        Drop every contact and publish the empty map.

        The costmap layer never clears a mark by itself, but Nav2 clears the
        whole costmap when it finds no path; after this the marks stay away.
        """
        response.success = bool(self.pts)
        response.message = f'{len(self.pts)} contacts forgotten'
        self.cells, self.runs, self.pts = {}, [], []
        self._dirty = self._dirty or bool(self.map_file)
        if self.frame is not None:
            self._publish_grid()
            self._publish_markers()
            self._publish_cloud()
        self.get_logger().info(f'bump_map: {response.message}')
        return response

    def _flush(self) -> None:
        """Write the contacts file if it is out of date (every 2 s and at shutdown)."""
        if not (self._dirty and self.map_file):
            return
        # restored contacts still waiting for the /map must not be lost
        pts = self._pending + self.pts
        geom = self._map_geom if self._map_geom is not None else (
            self._saved_geom if self._pending else None)
        try:
            save_contacts(self.map_file, self.target_frame, pts, geom)
            self._dirty = False
        except OSError as err:
            self.get_logger().warn(
                'bump_map: cannot save %s: %s' % (self.map_file, err),
                throttle_duration_sec=30.0)

    def destroy_node(self):
        # main() ends here after SIGINT / an external shutdown too
        self._flush()
        return super().destroy_node()

    def _publish_event(self, now, cx, cy, rx, ry, ax, ay, heading, side) -> None:
        ev = BumpEvent()
        ev.header.frame_id = self.frame
        ev.header.stamp = now.to_msg()
        ev.contact = Point(x=cx, y=cy, z=0.0)
        ev.robot = Point(x=rx, y=ry, z=0.0)
        ev.approach = Point(x=ax, y=ay, z=0.0)
        ev.heading = heading
        ev.side = SIDE_CODE[side]
        self.event_pub.publish(ev)

    def _publish(self) -> None:
        if self.frame is None or not self.cells:
            return
        self._publish_grid()
        self._publish_markers()
        self._publish_cloud()

    def _publish_grid(self) -> None:
        xs = [ix for ix, _ in self.cells] or [0]        # empty after ~/forget
        ys = [iy for _, iy in self.cells] or [0]
        margin = 2
        minx, maxx = min(xs) - margin, max(xs) + margin
        miny, maxy = min(ys) - margin, max(ys) + margin
        w = maxx - minx + 1
        h = maxy - miny + 1
        data = [-1] * (w * h)                       # -1 = unknown (not bumped)
        for (ix, iy), hits in self.cells.items():
            if hits >= self.min_hits:
                data[(iy - miny) * w + (ix - minx)] = 100
        grid = OccupancyGrid()
        grid.header.frame_id = self.frame
        grid.header.stamp = self.get_clock().now().to_msg()
        grid.info.resolution = self.res
        grid.info.width = w
        grid.info.height = h
        grid.info.origin.position.x = minx * self.res
        grid.info.origin.position.y = miny * self.res
        grid.info.origin.orientation.w = 1.0
        grid.data = data
        self.grid_pub.publish(grid)

    def _publish_cloud(self) -> None:
        if self.cloud_pub is None:
            return
        kept = self.cells
        m = self.static_map
        if self.map_margin > 0.0:
            # a mark in the costmap is never cleared: publish nothing until the
            # /map that says which contacts it has already
            if m is None or m.header.frame_id != self.frame:
                return
            kept = {k: n for k, n in self.cells.items() if not explained_by_map(
                (k[0] + 0.5) * self.res, (k[1] + 0.5) * self.res,
                m.info, m.data, self.map_margin)}
        cells = disc_cells(kept, self.min_hits,
                           max(0, int(round(self.disc_r / self.res))))
        cloud = PointCloud2()
        cloud.header.frame_id = self.frame
        cloud.header.stamp = self.get_clock().now().to_msg()
        cloud.height = 1
        cloud.width = len(cells)
        cloud.fields = [
            PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
            for i, n in enumerate(('x', 'y', 'z'))]
        cloud.is_bigendian = False
        cloud.point_step = 12
        cloud.row_step = 12 * len(cells)
        cloud.is_dense = True
        # z 5 cm: inside any costmap's obstacle height band
        cloud.data = pack_xyz(
            ((ix + 0.5) * self.res, (iy + 0.5) * self.res, 0.05) for ix, iy in cells)
        self.cloud_pub.publish(cloud)

    def _marker(self, mid, mtype, scale) -> Marker:
        m = Marker()
        m.header.frame_id = self.frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'bump_map'
        m.id = mid
        m.type = mtype
        m.action = Marker.ADD
        m.scale.x = scale
        m.scale.y = scale
        m.pose.orientation.w = 1.0
        return m

    def _publish_markers(self) -> None:
        walls = self._marker(0, Marker.LINE_LIST, 0.02)
        walls.color = ColorRGBA(r=0.9, g=0.2, b=0.2, a=1.0)
        for run in self.runs:
            for i in range(len(run) - 1):
                walls.points.append(Point(x=run[i][0], y=run[i][1], z=0.05))
                walls.points.append(
                    Point(x=run[i + 1][0], y=run[i + 1][1], z=0.05))
        pts = self._marker(1, Marker.POINTS, 0.04)
        for (x, y, side) in self.pts:
            pts.points.append(Point(x=x, y=y, z=0.05))
            r, g, b = SIDE_COLOR[side]
            pts.colors.append(ColorRGBA(r=r, g=g, b=b, a=1.0))
        self.marker_pub.publish(MarkerArray(markers=[walls, pts]))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = BumpMap()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
