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
Estimate the floor cleaned so far from where the robot believes it has driven.

The coverage_planner skips waypoints that are already clean and gap-fills what
is left, but something has to tell it what is clean. In the sim the
ground-truth coverage_meter does; a robot has no ground truth. This node
publishes the same two topics from localization alone, by sweeping the cleaning
disk along the TF pose, so it runs in the sim and on the robot.

  subscribes  map              nav_msgs/OccupancyGrid  (latched; the first one)
  subscribes  cleaning_active  std_msgs/Bool           (latched; sweep while True)
  looks up    TF global_frame -> robot_base_frame
  publishes   ~/covered_grid   nav_msgs/OccupancyGrid  (latched; 100 = covered)
  publishes   ~/ratio          std_msgs/Float32
  service     ~/reset          std_srvs/Trigger        (forget the covered floor)

The floor that counts is the coverage_meter's, given the same radii, so
coverage_target means the same with either. The estimate is only as good as the
localization. Covered floor is only forgotten on ~/reset, which coverage_planner
calls before the next job.
"""

from array import array
import math

from nav_msgs.msg import OccupancyGrid

import numpy as np

from oomwoo_coverage.coverage_planner_node import (
    _dilate, _flood_fill, _nearest_true, latched_qos, OCC_THRESH)

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from std_msgs.msg import Bool, Float32

from std_srvs.srv import Trigger

from tf2_ros import Buffer, TransformException, TransformListener

SWEEP_PERIOD_S = 0.05       # 1-2 cm of travel
PUBLISH_PERIOD_S = 1.0      # as the coverage_meter


class CoverageBelief:
    """The cells a cleaning disk has covered along a stream of poses (no ROS)."""

    def __init__(self, free, resolution, origin_xy, cleaning_radius=0.16,
                 robot_radius=0.175, edge_margin=0.15, max_pose_step=0.5):
        self.free = free
        self.resolution = resolution
        self.origin_xy = origin_xy
        self.disk_r = max(1, int(round(cleaning_radius / resolution)))
        self.robot_r = max(1, int(round(robot_radius / resolution)))
        self.edge_r = int(round(edge_margin / resolution))
        self.max_pose_step = max_pose_step
        self.covered = np.zeros_like(free)
        self.serviceable = None     # the cells that count; needs a first pose
        self.last_xy = None

    def add_pose(self, x, y) -> bool:
        """
        Sweep the disk from the previous pose to this one.

        A step longer than max_pose_step is a relocalization, not driving:
        nothing is swept, the path goes on from here, and the result is False.
        """
        if self.serviceable is None:
            self._find_serviceable(x, y)
        last, self.last_xy = self.last_xy, (x, y)
        if last is None:
            self._stamp(x, y)
            return True
        dx, dy = x - last[0], y - last[1]
        dist = math.hypot(dx, dy)
        if dist > self.max_pose_step:
            return False
        # half-cell steps leave no gaps, however far apart the poses are
        n = max(1, math.ceil(dist / (0.5 * self.resolution)))
        for i in range(1, n + 1):
            self._stamp(last[0] + dx * i / n, last[1] + dy * i / n)
        return True

    def lift(self) -> None:
        """Forget the previous pose: do not sweep from it to the next one."""
        self.last_xy = None

    def ratio(self) -> float:
        """Return the covered share of the serviceable floor, 0.0 before a pose."""
        if self.serviceable is None:
            return 0.0
        return float(self.covered.sum() / max(1, self.serviceable.sum()))

    def _cell(self, x, y):
        return (int((x - self.origin_xy[0]) / self.resolution),
                int((y - self.origin_xy[1]) / self.resolution))

    def _find_serviceable(self, x, y) -> None:
        # Same definition as CoverageMeter._ensure_reachable: what the disk can
        # reach from here, less the edge band that floor-care cleans. The two
        # must agree (test_estimator_matches_meter.py in oomwoo_sim_support).
        start = _nearest_true(self.free, *self._cell(x, y), max_r=20)
        if start is None:
            return
        reach = _flood_fill(self.free, start)
        drivable = reach & ~_dilate(~self.free, self.robot_r)
        self.serviceable = (_dilate(drivable, self.disk_r) & reach
                            & ~_dilate(~self.free, self.edge_r))

    def _stamp(self, x, y) -> None:
        if self.serviceable is None:
            return
        cx, cy = self._cell(x, y)
        r = self.disk_r
        h, w = self.covered.shape
        y0, y1 = max(0, cy - r), min(h, cy + r + 1)
        x0, x1 = max(0, cx - r), min(w, cx + r + 1)
        if y0 >= y1 or x0 >= x1:
            return                  # off the map
        ys, xs = np.ogrid[y0:y1, x0:x1]
        disk = (ys - cy) ** 2 + (xs - cx) ** 2 <= r * r
        self.covered[y0:y1, x0:x1] |= disk & self.serviceable[y0:y1, x0:x1]


class CoverageEstimator(Node):

    def __init__(self) -> None:
        super().__init__('coverage_estimator')
        # names and defaults are the coverage_meter's
        self.declare_parameter('cleaning_radius', 0.16)
        self.declare_parameter('robot_radius', 0.175)
        self.declare_parameter('edge_margin', 0.15)
        self.declare_parameter('max_pose_step_m', 0.5)
        self.declare_parameter('global_frame', 'map')
        self.declare_parameter('robot_base_frame', 'base_footprint')
        self.global_frame = self.get_parameter('global_frame').value
        self.base_frame = self.get_parameter('robot_base_frame').value

        self.map_info = None
        self.belief = None
        self.active = False

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(
            OccupancyGrid, 'map', self._on_map, latched_qos())
        self.create_subscription(
            Bool, 'cleaning_active', self._on_active, latched_qos())
        self.covered_pub = self.create_publisher(
            OccupancyGrid, '~/covered_grid', latched_qos())
        self.ratio_pub = self.create_publisher(Float32, '~/ratio', 10)
        self.create_service(Trigger, '~/reset', self._on_reset)
        self.create_timer(SWEEP_PERIOD_S, self._sweep)
        self.create_timer(PUBLISH_PERIOD_S, self._publish)
        self.get_logger().info('coverage_estimator up; waiting for the map')

    def _on_map(self, msg: OccupancyGrid) -> None:
        if self.belief is not None:
            return
        grid = np.asarray(msg.data, dtype=np.int8).reshape(
            msg.info.height, msg.info.width)
        origin = msg.info.origin.position
        self.map_info = msg.info
        self.belief = CoverageBelief(
            (grid >= 0) & (grid < OCC_THRESH), msg.info.resolution,
            (origin.x, origin.y),
            cleaning_radius=self.get_parameter('cleaning_radius').value,
            robot_radius=self.get_parameter('robot_radius').value,
            edge_margin=self.get_parameter('edge_margin').value,
            max_pose_step=self.get_parameter('max_pose_step_m').value)

    def _on_active(self, msg: Bool) -> None:
        if msg.data == self.active:
            return
        self.active = msg.data
        if self.belief is not None:
            self.belief.lift()      # it may have moved while not cleaning
            self.get_logger().info(
                f'cleaning {"started" if self.active else "stopped"}, '
                f'{self.belief.ratio():.1%} covered')

    def _on_reset(self, _request, response):
        if self.belief is not None:
            self.belief.covered[:] = False
            self.belief.lift()
        self._publish()     # before the answer: the latched grid must not be the old one
        response.success = True
        return response

    def _sweep(self) -> None:
        if self.belief is None or not self.active:
            return
        try:
            pose = self.tf_buffer.lookup_transform(
                self.global_frame, self.base_frame, rclpy.time.Time())
        except TransformException as exc:
            self.belief.lift()
            self.get_logger().warn(
                f'no pose, coverage is not being tracked: {exc}',
                throttle_duration_sec=5.0)
            return
        at = pose.transform.translation
        if not self.belief.add_pose(at.x, at.y):
            self.get_logger().warn(
                f'pose jumped to ({at.x:.2f}, {at.y:.2f}); the floor in '
                'between is not counted as covered')

    def _publish(self) -> None:
        # from the map on, so the planner sees a ratio before its sweep starts
        if self.belief is None:
            return
        grid = OccupancyGrid()
        grid.header.frame_id = self.global_frame
        grid.header.stamp = self.get_clock().now().to_msg()
        grid.info = self.map_info
        grid.data = array('b', (self.belief.covered * np.int8(100)).tobytes())
        self.covered_pub.publish(grid)
        self.ratio_pub.publish(Float32(data=self.belief.ratio()))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = CoverageEstimator()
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
