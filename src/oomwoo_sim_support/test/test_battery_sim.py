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
"""The simulated battery: what drains it, and when the dock charges it."""

import math

from nav_msgs.msg import Odometry

from oomwoo_sim_support.battery_sim_node import BatterySim, charge_power, DEFAULTS, touching

import pytest

import rclpy
from rclpy.duration import Duration

from sensor_msgs.msg import BatteryState

from std_msgs.msg import Bool

DOCK = (2.0, 1.0, math.radians(90.0))       # the bay opens towards -y


def robot(depth, lateral=0.0, off_deg=0.0):
    """Return the pose of a robot that far into the bay, tail first."""
    return (DOCK[0] - lateral, DOCK[1] + depth, DOCK[2] + math.pi + math.radians(off_deg))


def test_contact_needs_the_robot_all_the_way_in_and_straight():
    seated = DEFAULTS['bay_depth_m'] - DEFAULTS['body_radius_m'] - 0.015   # dock_drive's stop
    assert touching(robot(seated), DOCK, DEFAULTS)
    assert touching(robot(seated, 0.012, 4.0), DOCK, DEFAULTS)
    assert not touching(robot(seated - 0.02), DOCK, DEFAULTS)
    assert not touching(robot(seated, 0.02), DOCK, DEFAULTS)
    assert not touching(robot(seated, 0.0, 8.0), DOCK, DEFAULTS)
    assert not touching(robot(seated, 0.0, 180.0), DOCK, DEFAULTS)         # nose first


def test_charging_slows_down_above_80_percent():
    assert charge_power(0.2, DEFAULTS) == DEFAULTS['charge_w']
    assert charge_power(0.8, DEFAULTS) == pytest.approx(DEFAULTS['charge_w'])
    assert charge_power(0.9, DEFAULTS) == pytest.approx(0.5 * DEFAULTS['charge_w'])
    assert charge_power(1.0, DEFAULTS) > 0.0


def test_cleaning_drains_it_and_the_dock_fills_it():
    rclpy.init()
    node = BatterySim()
    try:
        sent = []
        node.pub.publish = sent.append

        def half_an_hour_at(pose):
            odom = Odometry()
            odom.pose.pose.position.x, odom.pose.pose.position.y = pose[:2]
            odom.pose.pose.orientation.z = math.sin(pose[2] / 2.0)
            odom.pose.pose.orientation.w = math.cos(pose[2] / 2.0)
            node._on_odom(odom)
            node.t_last = node.get_clock().now() - Duration(seconds=1800)
            node._tick()
            return sent[-1]

        node.dock = DOCK
        node._on_active(Bool(data=True))
        msg = half_an_hour_at((0.0, 0.0, 0.0))
        left = 1.0 - 0.5 * DEFAULTS['cleaning_w'] / DEFAULTS['capacity_wh']
        assert msg.percentage == pytest.approx(left, abs=0.01) and msg.current < 0.0
        assert msg.power_supply_status == BatteryState.POWER_SUPPLY_STATUS_DISCHARGING
        node.level = 0.3
        msg = half_an_hour_at(robot(0.0505))
        assert 0.5 < msg.percentage < 0.6 and msg.current > 0.0
        assert msg.power_supply_status == BatteryState.POWER_SUPPLY_STATUS_CHARGING
        for _ in range(3):
            msg = half_an_hour_at(robot(0.0505))
        assert msg.percentage == 1.0
        assert msg.power_supply_status == BatteryState.POWER_SUPPLY_STATUS_FULL
    finally:
        node.destroy_node()
        rclpy.shutdown()
