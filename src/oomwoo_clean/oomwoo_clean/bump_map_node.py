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
    toward the side that fired -- more principled than a fixed per-half angle.
    place_along:=heading takes the robot's heading instead: the robot is often
    turning or backing when a bumper fires, and the approach then points away
    from the bumper;
  * accumulates it into a sparse occupancy grid -> /bump_map (latched); a cell
    counts hits so repeated contacts reinforce a wall and a one-off stays faint;
  * connects consecutive contacts into wall segments -> /bump_map/walls, but
    starts a NEW segment when the sides alternate left<->right (the wall ended)
    or the gap is too big -- same-side or a `both` continues the run;
  * publishes a /bump_event (oomwoo_msgs/BumpEvent): contact, robot, approach,
    heading, side -- the seam where richer optical-interrupter bumpers (per-side
    depress amount + rate -> exact contact angle) plug in later;
  * with clear_radius > 0, forgets a contact once the robot centre comes that
    close to it: the body then covers the spot, so what was touched there has
    moved (a shoe or a bin the robot pushed) or the estimate was off;
  * with publish_costmap, publishes /bump_map/costmap (OccupancyGrid with
    /map's geometry, latched, sent again whenever it changes): 100 within
    costmap_disc_radius of every contact the map does not explain, -1
    elsewhere, for a Nav2 StaticLayer in a costmap with use_maximum: true
    (a StaticLayer otherwise overwrites the layers below it) -- the planners then route
    around what the bumpers found, and a forgotten contact leaves the costmap
    too. A contact is explained (a brush against something /map has) when an
    occupied or unknown /map cell lies within map_explain_tolerance of the
    bumper half that fired, at bumper_radius from the robot centre. With
    costmap_join_distance > 0, two such contacts that close are joined by a
    line: the robot cannot pass between them, and two touches of one face of
    a box are that face;
  * with map_file set, keeps the contacts across runs: it loads them once it
    maps in target_frame and saves them after every change there, so the
    next cleaning of the same map starts knowing what the last one touched.

Values are ROS parameters; the launch seeds them from `kaia set bump_map.*` and
they are live.
"""

from array import array
from collections import deque
import json
import math
import os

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

from std_msgs.msg import ColorRGBA

from tf2_ros import Buffer, TransformException, TransformListener

from visualization_msgs.msg import Marker, MarkerArray

SIDE_CODE = {'both': BumpEvent.SIDE_BOTH,
             'left': BumpEvent.SIDE_LEFT,
             'right': BumpEvent.SIDE_RIGHT}
SIDE_COLOR = {'both': (1.0, 0.9, 0.1), 'left': (0.2, 0.4, 1.0),
              'right': (0.2, 0.9, 0.3)}
PLACE_ALONG = ('approach', 'heading')


def latched_qos() -> QoSProfile:
    return QoSProfile(
        depth=1, history=QoSHistoryPolicy.KEEP_LAST,
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)


def near_obstacle(x, y, info, data, tol) -> bool:
    """
    Return True if an occupied or unknown map cell lies within tol of (x, y).

    info and data are an OccupancyGrid's (unrotated). Off the map counts as
    unknown space.
    """
    res = info.resolution
    mx = int(math.floor((x - info.origin.position.x) / res))
    my = int(math.floor((y - info.origin.position.y) / res))
    if not (0 <= mx < info.width and 0 <= my < info.height):
        return True
    r = int(round(tol / res))
    for j in range(max(0, my - r), min(info.height, my + r + 1)):
        for i in range(max(0, mx - r), min(info.width, mx + r + 1)):
            if (i - mx) ** 2 + (j - my) ** 2 > r * r:
                continue
            v = data[j * info.width + i]
            if v < 0 or v >= 50:
                return True
    return False


# the bumper halves, in degrees from the heading: each switch covers a 90 deg
# half of the front arc; both at once is a contact at the front or one on each
BUMPER_HALVES = {'left': (0.0, 90.0), 'right': (-90.0, 0.0)}
BOTH_FRONT = (-25.0, 25.0)


def arc_explained(rx, ry, heading, side, info, data, radius, tol) -> bool:
    """
    Return True if the map has an obstacle where the bumper half that fired is.

    Such a contact is a brush against something the map already has.
    (rx, ry, heading) is the robot pose at the contact, radius the bumper's
    from the robot centre. For 'both' the obstacle must be at the front, or
    the map must explain each half on its own.
    """
    def explains(lo, hi, n=10):
        for k in range(n):
            a = heading + math.radians(lo + (hi - lo) * k / (n - 1))
            if near_obstacle(rx + radius * math.cos(a), ry + radius * math.sin(a),
                             info, data, tol):
                return True
        return False
    if side in BUMPER_HALVES:
        return explains(*BUMPER_HALVES[side])
    return explains(*BOTH_FRONT) or all(explains(*h) for h in BUMPER_HALVES.values())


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


def joined_cells(cells, max_cells):
    """
    Return the cells plus every cell on the segment between two cells at most max_cells apart.

    Two contacts closer than the robot is wide leave no gap it could use, and
    two touches of one face of a box are that face: joining them covers it.
    """
    out = set(cells)
    pts = sorted(set(cells))
    lim = max_cells * max_cells
    for i, (x0, y0) in enumerate(pts):
        for x1, y1 in pts[i + 1:]:
            d2 = (x1 - x0) ** 2 + (y1 - y0) ** 2
            if d2 > lim or d2 <= 2:
                continue
            n = int(math.ceil(2.0 * math.sqrt(d2)))
            for k in range(1, n):
                out.add((int(round(x0 + (x1 - x0) * k / n)), int(round(y0 + (y1 - y0) * k / n))))
    return out


def costmap_data(cells, info, radius):
    """
    Return OccupancyGrid data for the map info: 100 within radius cells of a cell, else -1.

    -1 (no information) everywhere else, so a StaticLayer that takes the
    maximum leaves those cells to the map and the other layers. cells are
    (ix, iy) contact cells on the same grid as info (index = floor of
    (coordinate - origin) / resolution); cells off the map draw what part of
    their disc falls on it.
    """
    w, h = info.width, info.height
    data = array('b', [-1]) * (w * h)
    for ix, iy in disc_cells({c: 1 for c in cells}, 1, radius):
        if 0 <= ix < w and 0 <= iy < h:
            data[iy * w + ix] = 100
    return data


def load_contacts(path, frame):
    """
    Return the contacts saved in path for frame: [(x, y, side, rx, ry, rth), ...].

    (x, y) is the contact estimate and (rx, ry, rth) the robot pose when it was
    made. A missing, unreadable or malformed file, or one saved in another
    frame, gives no contacts: the map then starts empty, as without a file.
    """
    try:
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        if data.get('frame') != frame:
            return []
        contacts = data.get('contacts', [])
    except (OSError, ValueError, TypeError, AttributeError):
        return []
    out = []
    for c in contacts if isinstance(contacts, list) else []:
        # one bad entry costs that entry, not the file
        try:
            if len(c) != 6 or c[2] not in SIDE_CODE:
                continue
            x, y, rx, ry, rth = (float(c[i]) for i in (0, 1, 3, 4, 5))
        except (ValueError, TypeError):
            continue
        if all(math.isfinite(v) for v in (x, y, rx, ry, rth)):
            out.append((x, y, c[2], rx, ry, rth))
    return out


def save_contacts(path, frame, pts) -> None:
    """Write the contacts to path atomically (a reader never sees half a file)."""
    tmp = f'{path}.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump({'frame': frame,
                   'contacts': [[round(x, 4), round(y, 4), side,
                                 round(rx, 4), round(ry, 4), round(rth, 4)]
                                for x, y, side, rx, ry, rth in pts]}, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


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
        # 'approach' (default) or 'heading': the direction a contact is placed
        # in, before the side bias
        self.place_along = self.declare_parameter('place_along', 'approach').value
        if self.place_along not in PLACE_ALONG:
            self.get_logger().warn(
                'bump_map: place_along %r is not one of %s; using approach'
                % (self.place_along, PLACE_ALONG))
            self.place_along = 'approach'
        # forget a contact once the robot centre comes this close (m; 0 = never);
        # it must stay below contact_radius, or every new contact goes at once
        self.clear_r = self.declare_parameter('clear_radius', 0.0).value
        if self.clear_r > 0.0 and self.clear_r >= self.radius:
            self.get_logger().warn(
                'bump_map: clear_radius %.3f is not below contact_radius %.3f; '
                'not forgetting contacts' % (self.clear_r, self.radius))
            self.clear_r = 0.0
        # /bump_map/costmap (off unless publish_costmap): the contacts /map does
        # not explain, each grown to a disc of costmap_disc_radius, which the
        # costmap's own inflation then grows further. A contact is explained
        # when /map has an obstacle or unknown space within
        # map_explain_tolerance of the bumper half that fired, bumper_radius
        # from the robot centre (0 = every contact counts)
        self.costmap_on = self.declare_parameter('publish_costmap', False).value
        self.disc_r = self.declare_parameter('costmap_disc_radius', 0.10).value
        # join two contacts at most this far apart (m; 0 = never): the robot
        # cannot pass between them anyway (its diameter is 0.35 m)
        self.join_d = self.declare_parameter('costmap_join_distance', 0.0).value
        self.explain_tol = self.declare_parameter('map_explain_tolerance', 0.05).value
        self.bumper_r = self.declare_parameter('bumper_radius', 0.175).value
        self.static_map = None
        self._costmap_dirty = False
        self._unexplained_n = None
        # map_file: contacts persist across runs (in target_frame only; '' = off)
        self.map_file = self.declare_parameter('map_file', '').value
        self._saved = load_contacts(self.map_file, self.target_frame) \
            if self.map_file else []

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.grid_pub = self.create_publisher(
            OccupancyGrid, 'bump_map', latched_qos())
        self.marker_pub = self.create_publisher(
            MarkerArray, 'bump_map/walls', latched_qos())
        self.costmap_pub = None
        if self.costmap_on:
            self.costmap_pub = self.create_publisher(
                OccupancyGrid, 'bump_map/costmap', latched_qos())
            self.create_subscription(
                OccupancyGrid, 'map', self._on_map, latched_qos())
        self.event_pub = self.create_publisher(BumpEvent, 'bump_event', 10)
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
        # contacts [(x, y, side, rx, ry, rth), ...]: the estimate and the
        # robot pose it was made from
        self.pts = []

        self.create_timer(1.0 / hz, self._tick)
        self.create_timer(1.0 / max(pub_hz, 1e-3), self._publish)
        self.add_on_set_parameters_callback(self._on_params)
        self.get_logger().info(
            'bump_map: building the tactile obstacle map from bumper contacts')

    def _on_params(self, params) -> SetParametersResult:
        new = {p.name: p.value for p in params}
        clear = new.get('clear_radius', self.clear_r)
        if clear > 0.0 and clear >= new.get('contact_radius', self.radius):
            return SetParametersResult(
                successful=False,
                reason='clear_radius must stay below contact_radius')
        if new.get('place_along', self.place_along) not in PLACE_ALONG:
            return SetParametersResult(
                successful=False, reason='place_along must be one of %s' % (PLACE_ALONG,))
        for p in params:
            if p.name == 'contact_radius':
                self.radius = p.value
            elif p.name == 'contact_offset_deg':
                self.side_deg = p.value
            elif p.name == 'max_segment_gap':
                self.max_gap = p.value
            elif p.name == 'occupied_min_hits':
                self.min_hits = p.value
                self._costmap_dirty = True
            elif p.name == 'bumper_radius':
                self.bumper_r = p.value
                self._costmap_dirty = True
            elif p.name == 'refractory_sec':
                self.refractory = p.value
            elif p.name == 'approach_dt':
                self.approach_dt = p.value
            elif p.name == 'bumper_fresh_sec':
                self.fresh = Duration(seconds=p.value)
            elif p.name == 'clear_radius':
                self.clear_r = p.value
            elif p.name == 'place_along':
                self.place_along = p.value
            elif p.name == 'costmap_disc_radius':
                self.disc_r = p.value
                self._costmap_dirty = True
            elif p.name == 'costmap_join_distance':
                self.join_d = p.value
                self._costmap_dirty = True
            elif p.name == 'map_explain_tolerance':
                self.explain_tol = p.value
                self._costmap_dirty = True
        return SetParametersResult(successful=True)

    def _on_map(self, msg: OccupancyGrid) -> None:
        self.static_map = msg
        self._costmap_dirty = True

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
        self.pts.extend(self._saved)
        self._rebuild_cells()
        self.get_logger().info(
            'bump_map: %d contacts from %s' % (len(self._saved), self.map_file))
        self._saved = []
        self._publish()

    def _key(self, x, y):
        return (int(math.floor(x / self.res)), int(math.floor(y / self.res)))

    def _rebuild_cells(self) -> None:
        self.cells = {}
        for c in self.pts:
            key = self._key(c[0], c[1])
            self.cells[key] = self.cells.get(key, 0) + 1
        self._costmap_dirty = True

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
        self.pts = [(*xf(x, y), side, *xf(rx, ry), rth + yaw)
                    for (x, y, side, rx, ry, rth) in self.pts]
        self.runs = [[xf(x, y) for (x, y) in run] for run in self.runs]
        self._rebuild_cells()
        self._hist.clear()
        self.frame = self.target_frame
        self.get_logger().info(
            'bump_map: localization up -- rebased %d contacts into [%s]'
            % (len(self.pts), self.frame))
        self._restore()
        if self.pts:
            self._save()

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
        self._forget_driven_through()
        if self._costmap_dirty:
            self._publish_costmap()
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
        # place the contact along the heading (the bumper is on the robot, and
        # the robot is often turning or backing when it fires) or along the
        # approach, biased to the side that fired
        base = adir if self.place_along == 'approach' else rth
        phi = math.radians(self.side_deg) * (
            1.0 if side == 'left' else -1.0 if side == 'right' else 0.0)
        cx = rx + self.radius * math.cos(base + phi)
        cy = ry + self.radius * math.sin(base + phi)
        self._add(cx, cy, side, rx, ry, rth)
        self._publish_event(now, cx, cy, rx, ry, ax, ay, rth, side)
        return True

    def _add(self, x, y, side, rx, ry, rth) -> None:
        key = self._key(x, y)
        self.cells[key] = self.cells.get(key, 0) + 1
        self.pts.append((x, y, side, rx, ry, rth))
        self._costmap_dirty = True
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
        self._save()

    def _save(self) -> None:
        if self.map_file and self.frame == self.target_frame:
            try:
                save_contacts(self.map_file, self.frame, self.pts)
            except OSError as err:
                self.get_logger().warn(
                    'bump_map: cannot save %s: %s' % (self.map_file, err),
                    throttle_duration_sec=30.0)

    def _forget_driven_through(self) -> None:
        # the robot centre this close to a contact: the body covers the spot,
        # so nothing solid is there now (it was pushed away, or the estimate
        # was off). Rigid things the bumper found keep the robot out.
        if self.clear_r <= 0.0 or not self.pts or not self._hist:
            return
        _, rx, ry, _ = self._hist[-1]
        r2 = self.clear_r * self.clear_r
        keep = [c for c in self.pts if (c[0] - rx) ** 2 + (c[1] - ry) ** 2 > r2]
        if len(keep) == len(self.pts):
            return
        gone = {(c[0], c[1]) for c in self.pts} - {(c[0], c[1]) for c in keep}
        self.get_logger().info(
            'bump_map: forgot %d contact(s) the robot drove through at '
            '(%.2f, %.2f); %d left' % (len(self.pts) - len(keep), rx, ry, len(keep)))
        self.pts = keep
        # split a wall run where a forgotten contact was, not join across it
        runs = []
        for run in self.runs:
            seg = []
            for p in run:
                if p in gone:
                    if seg:
                        runs.append(seg)
                    seg = []
                else:
                    seg.append(p)
            if seg:
                runs.append(seg)
        self.runs = runs
        self._rebuild_cells()
        self._publish(force=True)
        self._save()

    def _publish_costmap(self) -> None:
        # /map's geometry exactly, or a StaticLayer would resize the costmap
        m = self.static_map
        if self.costmap_pub is None or m is None:
            return
        self._costmap_dirty = False
        info = m.info
        res = info.resolution
        ox, oy = info.origin.position.x, info.origin.position.y
        cells = {}
        if self.frame == m.header.frame_id:
            for (x, y, side, rx, ry, rth) in self.pts:
                if self.explain_tol > 0.0 and arc_explained(
                        rx, ry, rth, side, info, m.data, self.bumper_r, self.explain_tol):
                    continue
                key = (int(math.floor((x - ox) / res)), int(math.floor((y - oy) / res)))
                cells[key] = cells.get(key, 0) + 1
        kept = [k for k, n in cells.items() if n >= self.min_hits]
        n_contact_cells = len(kept)
        grid = OccupancyGrid()
        grid.header.frame_id = m.header.frame_id
        grid.header.stamp = self.get_clock().now().to_msg()
        grid.info = info
        if self.join_d > 0.0:
            kept = joined_cells(kept, self.join_d / res)
        grid.data = costmap_data(kept, info, max(0, int(round(self.disc_r / res))))
        self.costmap_pub.publish(grid)
        if n_contact_cells != self._unexplained_n:
            self._unexplained_n = n_contact_cells
            self.get_logger().info(
                'bump_map: %d contacts; %d map cells of them not explained by the map'
                % (len(self.pts), n_contact_cells))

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

    def _publish(self, force=False) -> None:
        # force: also when the last contact was just forgotten
        if self.frame is None or not (self.cells or force):
            return
        self._publish_grid()
        self._publish_markers()

    def _publish_grid(self) -> None:
        xs = [ix for ix, _ in self.cells] or [0]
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
        for (x, y, side, *_pose) in self.pts:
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
