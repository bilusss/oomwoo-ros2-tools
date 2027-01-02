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
Simulate the robot's battery, and the charging contacts of its dock.

Gazebo has no battery that a dock could charge, so this drains one by what the
robot is doing and fills it while the robot's TRUE pose puts its contacts on
those of the dock. Docking software that only believes it has docked gets no
charge, as on the real robot.

The loads are guesses for a 4S pack of 5.2 Ah: about two hours of cleaning.
`speedup` makes the clock of the battery run faster, for tests.

  subscribes  odom_truth       nav_msgs/Odometry  (ground truth; sim only)
  subscribes  odom             nav_msgs/Odometry  (used while odom_truth is silent)
  subscribes  cleaning_active  std_msgs/Bool      (latched; fan and brushes on)
  publishes   battery_state    sensor_msgs/BatteryState  (once a second)
"""

import math

from nav_msgs.msg import Odometry

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile

from sensor_msgs.msg import BatteryState

from std_msgs.msg import Bool

DEFAULTS = {
    # The dock's MOUTH in the world frame, yaw pointing INTO the bay, as for
    # ir_beacon_sim: kitchen_dining's vacuum_dock.
    'dock_x': -2.11,
    'dock_y': -0.5,
    'dock_yaw_deg': 180.0,
    'bay_depth_m': 0.240,        # mouth to the back face, where the contacts are
    'body_radius_m': 0.1745,
    'contact_reach_m': 0.025,    # how far the sprung contacts stick out
    'contact_half_width_m': 0.016,
    'contact_yaw_deg': 6.0,
    'capacity_wh': 75.0,
    'start': 1.0,                # share of the capacity at the start
    'idle_w': 6.0,               # computer and LiDAR
    'cleaning_w': 36.0,          # all of it while cleaning
    'charge_w': 40.0,            # less above 80 %
    'speedup': 1.0,
}


def touching(pose, dock, p) -> bool:
    """Return True if a robot at pose (x, y, yaw) has its contacts on the dock's."""
    c, s = math.cos(dock[2]), math.sin(dock[2])
    dx, dy = pose[0] - dock[0], pose[1] - dock[1]
    depth, lateral = c * dx + s * dy, -s * dx + c * dy
    gap = p['bay_depth_m'] - (depth + p['body_radius_m'])
    off = math.remainder(pose[2] - dock[2] - math.pi, 2.0 * math.pi)   # tail first
    return (gap < p['contact_reach_m'] and abs(lateral) < p['contact_half_width_m']
            and abs(off) < math.radians(p['contact_yaw_deg']))


def charge_power(level, p) -> float:
    """Return the charging power: constant up to 80 %, then falling to a tenth."""
    return p['charge_w'] * min(1.0, max(0.1, (1.0 - level) / 0.2))


class BatterySim(Node):
    """Drain and charge a battery from the robot's true pose."""

    def __init__(self) -> None:
        """Set up parameters, the subscriptions and the publisher."""
        super().__init__('battery_sim')
        for name, default in DEFAULTS.items():
            self.declare_parameter(name, default)
        self.p = {name: self.get_parameter(name).value for name in DEFAULTS}
        self.dock = (self.p['dock_x'], self.p['dock_y'],
                     math.radians(self.p['dock_yaw_deg']))
        self.level = float(self.p['start'])
        self.pose = None
        self.t_truth = None
        self.cleaning = False
        self.charging = False
        self.t_last = None
        self.pub = self.create_publisher(BatteryState, 'battery_state', 10)
        self.create_subscription(Odometry, 'odom_truth', self._on_truth, 10)
        self.create_subscription(Odometry, 'odom', self._on_odom, 10)
        self.create_subscription(
            Bool, 'cleaning_active', self._on_active,
            QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(1.0, self._tick)
        self.get_logger().info(
            'battery_sim: %.0f Wh at %.0f %%, dock at (%.2f, %.2f, %.0f deg)'
            % (self.p['capacity_wh'], 100.0 * self.level, self.p['dock_x'],
               self.p['dock_y'], self.p['dock_yaw_deg']))

    def _on_truth(self, msg: Odometry) -> None:
        self.t_truth = self.get_clock().now()
        self._set_pose(msg)

    def _on_odom(self, msg: Odometry) -> None:
        # /odom is the truth only when /odom_truth is silent
        if self.t_truth is None or (
                self.get_clock().now() - self.t_truth).nanoseconds > 1e9:
            self._set_pose(msg)

    def _set_pose(self, msg: Odometry) -> None:
        at, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.pose = (at.x, at.y, math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                                            1.0 - 2.0 * (q.y * q.y + q.z * q.z)))

    def _on_active(self, msg: Bool) -> None:
        self.cleaning = msg.data

    def _tick(self) -> None:
        """Advance the battery by the time since the last tick and report it."""
        now = self.get_clock().now()
        last, self.t_last = self.t_last, now
        if last is None or self.pose is None:
            return
        hours = (now - last).nanoseconds * 1e-9 / 3600.0 * self.p['speedup']
        charging = touching(self.pose, self.dock, self.p)
        if charging != self.charging:
            self.charging = charging
            self.get_logger().info('%s at %.0f %%' % (
                'charging' if charging else 'off the charger', 100.0 * self.level))
        load = self.p['cleaning_w'] if self.cleaning else self.p['idle_w']
        power = charge_power(self.level, self.p) if charging else -load
        self.level = min(1.0, max(0.0, self.level + power * hours / self.p['capacity_wh']))
        full = charging and self.level >= 1.0
        volts = 12.8 + 3.8 * self.level         # about what four cells in series have
        msg = BatteryState()
        msg.header.stamp = now.to_msg()
        msg.voltage = volts
        msg.current = 0.0 if full else power / volts
        msg.design_capacity = msg.capacity = self.p['capacity_wh'] / 14.8
        msg.charge = msg.capacity * self.level
        msg.percentage = self.level
        msg.temperature = float('nan')
        msg.power_supply_status = (
            BatteryState.POWER_SUPPLY_STATUS_FULL if full
            else BatteryState.POWER_SUPPLY_STATUS_CHARGING if charging
            else BatteryState.POWER_SUPPLY_STATUS_DISCHARGING)
        msg.power_supply_health = BatteryState.POWER_SUPPLY_HEALTH_GOOD
        msg.power_supply_technology = BatteryState.POWER_SUPPLY_TECHNOLOGY_LION
        msg.present = True
        self.pub.publish(msg)


def main(args=None) -> None:
    """Spin the battery until shutdown."""
    rclpy.init(args=args)
    node = BatterySim()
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
