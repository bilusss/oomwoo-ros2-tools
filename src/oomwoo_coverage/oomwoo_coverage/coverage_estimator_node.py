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
Belief-based coverage estimator for a real robot (no ground truth needed).

The coverage_planner consumes a ``covered_grid`` for gap-fill and for skipping
already clean waypoints. In simulation the ground-truth coverage_meter feeds
it; on a real robot this node does, from localization: it polls the TF
transform ``global_frame`` -> ``robot_base_frame`` (AMCL-corrected), stamps the
cleaning disk along the path with CoverageBelief, and republishes the result.

  sub  map              nav_msgs/OccupancyGrid  (transient_local)
  sub  cleaning_active  std_msgs/Bool           (transient_local; planner job)
  pub  ~/covered_grid   nav_msgs/OccupancyGrid  (transient_local; 100 = covered)
  pub  ~/ratio          std_msgs/Float32

Remap ``cleaning_active`` to ``/coverage_planner/cleaning_active`` and the
planner's ``covered_grid`` and ``coverage_ratio`` to
``/coverage_estimator/covered_grid`` and ``/coverage_estimator/ratio``. With
``gate_on_cleaning_active`` (default) nothing is stamped before the first True
message or after the job reports False, so driving to the dock is not counted.
The denominator is the meter's (robot_radius, cleaning_radius and edge_margin
must match the meter's), so ``coverage_target`` means the same on both. The
estimate is only as good as localization: jumps above ``max_pose_step_m``
are counted and never swept.
"""

from typing import Optional

from nav_msgs.msg import OccupancyGrid

from oomwoo_coverage.coverage_belief import CoverageBelief

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)

from std_msgs.msg import Bool, Float32

from tf2_ros import Buffer, TransformException, TransformListener


def latched_qos() -> QoSProfile:
    return QoSProfile(
        depth=1, history=QoSHistoryPolicy.KEEP_LAST,
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)


class CoverageEstimator(Node):
    def __init__(self) -> None:
        super().__init__('coverage_estimator')
        self.declare_parameter('cleaning_radius', 0.16)
        self.declare_parameter('max_pose_step_m', 0.5)
        self.declare_parameter('robot_radius', 0.175)
        self.declare_parameter('edge_margin', 0.15)
        self.declare_parameter('rate_hz', 20.0)
        self.declare_parameter('publish_period', 1.0)
        self.declare_parameter('global_frame', 'map')
        self.declare_parameter('robot_base_frame', 'base_footprint')
        self.declare_parameter('gate_on_cleaning_active', True)
        self.global_frame = self.get_parameter('global_frame').value
        self.base_frame = self.get_parameter('robot_base_frame').value
        self.gate = bool(self.get_parameter('gate_on_cleaning_active').value)
        rate_hz = float(self.get_parameter('rate_hz').value)
        publish_period = float(self.get_parameter('publish_period').value)

        self.belief = CoverageBelief(
            float(self.get_parameter('cleaning_radius').value),
            float(self.get_parameter('max_pose_step_m').value),
            float(self.get_parameter('robot_radius').value),
            float(self.get_parameter('edge_margin').value))
        self.map_info = None
        self.active = False       # latest cleaning_active; False until first msg
        self.tf_ok = True

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(OccupancyGrid, 'map', self._on_map, latched_qos())
        self.create_subscription(
            Bool, 'cleaning_active', self._on_active, latched_qos())
        self.covered_pub = self.create_publisher(
            OccupancyGrid, '~/covered_grid', latched_qos())
        self.ratio_pub = self.create_publisher(Float32, '~/ratio', 10)
        self.create_timer(1.0 / rate_hz, self._on_tick)
        self.create_timer(publish_period, self._publish)
        self.create_timer(10.0, self._status)
        self.get_logger().info(
            f'coverage_estimator up; pose from TF {self.global_frame} -> '
            f'{self.base_frame}, gated on cleaning_active: {self.gate}')

    def _on_map(self, msg: OccupancyGrid) -> None:
        if self.belief.has_map:
            return
        self.map_info = msg.info
        self.belief.set_map(
            msg.data, msg.info.width, msg.info.height, msg.info.resolution,
            msg.info.origin.position.x, msg.info.origin.position.y)
        self.get_logger().info(
            f'map {msg.info.width}x{msg.info.height} @ {msg.info.resolution:.3f}m')

    def _on_active(self, msg: Bool) -> None:
        if msg.data != self.active:
            # a new segment must not connect the old pose to the new one
            self.belief.restart_path()
            self.get_logger().info(f'cleaning_active -> {msg.data}')
        self.active = bool(msg.data)

    def _lookup_xy(self) -> Optional[tuple]:
        try:
            t = self.tf_buffer.lookup_transform(
                self.global_frame, self.base_frame, rclpy.time.Time())
        except TransformException as exc:
            if self.tf_ok:
                self.tf_ok = False
            self.get_logger().warn(
                f'TF {self.global_frame} -> {self.base_frame} unavailable '
                f'({exc}); coverage is NOT being tracked',
                throttle_duration_sec=5.0)
            return None
        self.tf_ok = True
        return (t.transform.translation.x, t.transform.translation.y)

    def _on_tick(self) -> None:
        if not self.belief.has_map or (self.gate and not self.active):
            return
        xy = self._lookup_xy()
        if xy is None:
            self.belief.restart_path()
            return
        before = self.belief.jumps
        self.belief.add_pose(xy[0], xy[1])
        if self.belief.jumps != before:
            self.get_logger().warn(
                f'pose jump #{self.belief.jumps} (> '
                f'{self.belief.max_pose_step} m): not swept, path restarted')

    def _publish(self) -> None:
        if not self.belief.has_map or self.belief.reachable is None:
            return
        g = OccupancyGrid()
        g.header.frame_id = self.global_frame
        g.header.stamp = self.get_clock().now().to_msg()
        g.info = self.map_info
        g.data = self.belief.grid_data()
        self.covered_pub.publish(g)
        self.ratio_pub.publish(Float32(data=float(self.belief.ratio())))

    def _status(self) -> None:
        self.get_logger().info(
            f'coverage_estimator ratio={self.belief.ratio():.4f} '
            f'jumps={self.belief.jumps} active={self.active}')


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
