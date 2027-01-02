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
"""The way home and back, against stand-ins for everything that drives the robot."""

import gc
import json
import math
import threading
import time

from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped, Twist

from nav2_msgs.action import NavigateToPose

from oomwoo_dock.dock_cycle_node import DockCycle

import pytest

import rclpy
from rclpy.action import ActionServer, CancelResponse
from rclpy.duration import Duration
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile
from rclpy.task import Future

from sensor_msgs.msg import BatteryState

from std_msgs.msg import Bool, Empty, String

from std_srvs.srv import Trigger

from tf2_ros import TransformBroadcaster

LATCHED = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
# the dock's mouth is at the origin and its bay opens towards -x
DOCKED, FLOOR = (0.05, 0.0, math.pi), (-3.0, 1.0, 0.0)
FAST = {'dock_x': 0.0, 'dock_y': 0.0, 'dock_yaw_deg': 0.0, 'retry_s': 0.2,
        'charge_timeout_s': 1.0, 'leave_speed': 0.5, 'planner_timeout_s': 3.0,
        'stuck_s': 0.8}


class World(Node):
    """
    Play everybody the robot is handed to, the battery and the floor.

    Nothing in here blocks: what takes time is put into `later` and done by the
    timer, so that one thread is enough for this and the node under test.
    """

    def __init__(self, pose):
        super().__init__('world')
        self.pose = pose
        self.level = 0.9
        self.contact = True         # the dock has power
        self.blocked = False        # Nav2 can't reach the dock
        self.wedged = 0.0           # Nav2 pushes on until somebody backs out so far
        self.visible = True         # dock_drive finds the dock
        self.hangs = False          # Nav2 never lets go of the planner's goal
        self.dock = DOCKED          # the robot's pose in it
        self.astray = 0.0           # AMCL is so far off, in x
        self.ahead = 0.0            # AMCL dates map -> odom so far into the future
        self.sent = [(0.0, 0.0)]    # (that time, astray)
        self.began = []             # how far TF was off when the planner got the robot
        self.knows = True           # localization_manager finds the pose
        self.findable = True        # dock_search finds the dock
        self.matching = self.searching = False
        self.matches = self.searches = 0
        self.search_takes = 0.4
        self.stuck = False          # the wheels turn, and the robot stays in the bay
        self.turned = 0.0           # by the wheels while it was stuck
        self.job = 'waiting'
        self.calls = []             # at the planner
        self.goals = 0
        self.nav_runs = self.docking = False
        self.speed = 0.0
        self.clash = []             # more than one of them driving
        self.later = []             # (when, what)
        self.job_pub = self.create_publisher(String, 'coverage_planner/status', LATCHED)
        for name in ('start', 'pause', 'resume', 'cancel'):
            self.create_service(
                Trigger, 'coverage_planner/' + name,
                lambda _request, response, name=name: self._planner(name, response))
        self.server = ActionServer(
            self, NavigateToPose, 'navigate_to_pose', self._drive,
            cancel_callback=lambda _goal: CancelResponse.ACCEPT)
        self.drive_pub = self.create_publisher(String, 'dock_drive/state', 10)
        self.create_subscription(Bool, 'dock_drive/enable', self._dock, 10)
        self.lost_pub = self.create_publisher(Empty, 'localization_lost', 10)
        self.action_pub = self.create_publisher(
            String, 'localization_manager/recovery_action', 10)
        self.create_service(Trigger, 'localization_manager/recover', self._recover)
        self.pose_pub = self.create_publisher(
            PoseWithCovarianceStamped, 'initialpose', 10)
        self.create_subscription(
            PoseWithCovarianceStamped, 'initialpose', self._on_initialpose, 10)
        self.search_pub = self.create_publisher(String, 'dock_search/state', 10)
        self.create_subscription(Bool, 'dock_search/enable', self._search, 10)
        self.battery_pub = self.create_publisher(BatteryState, 'battery_state', 10)
        self.create_subscription(Twist, 'cmd_vel', self._on_twist, 10)
        self.tf = TransformBroadcaster(self)
        self.create_timer(0.02, self._step)
        self.say()

    def after(self, seconds, what):
        self.later.append((time.time() + seconds, what))

    def say(self, job=None):
        self.job = job or self.job
        self.job_pub.publish(String(data=json.dumps(
            {'state': self.job, 'reason_code': '', 'source': 'coverage_planner'})))

    def _planner(self, name, response):
        self.calls.append(name)
        busy, paused = self.job == 'cleaning', self.job == 'paused'
        response.success = {'start': not busy and not paused, 'pause': busy,
                            'resume': paused, 'cancel': busy or paused}[name]
        if response.success and name in ('start', 'resume'):
            now = time.time()
            self.began.append([astray for when, astray in self.sent if when <= now][-1])
            self.say('cleaning')
        elif response.success:
            self.say('stopping')    # Nav2 takes a moment to let go
            if not self.hangs:
                self.after(0.3, lambda: self.say('paused' if name == 'pause' else 'cancelled'))
        return response

    async def _drive(self, handle):
        self.goals += 1
        self.nav_runs = True
        end = time.time() + 0.4
        while (time.time() < end or self.wedged > 0.0) and not handle.is_cancel_requested:
            tick = Future()
            self.after(0.02, lambda: tick.set_result(None))
            await tick
        self.nav_runs = False
        if handle.is_cancel_requested:
            handle.canceled()
        elif self.blocked or math.dist(self.pose[:2], self.dock[:2]) < 0.3:
            handle.abort()          # nor can it plan from inside the bay
        else:
            at = handle.request.pose.pose
            self.pose = (at.position.x - self.astray, at.position.y,
                         2.0 * math.atan2(at.orientation.z, at.orientation.w))
            handle.succeed()
        return NavigateToPose.Result()

    def in_front(self):
        """Return True with the tail to the dock, 0.8 m from its mouth."""
        x, y, yaw = self.dock
        return (math.dist(self.pose[:2], (x + 0.85 * math.cos(yaw), y + 0.85 * math.sin(yaw)))
                < 0.01 and math.cos(self.pose[2] - yaw) > 0.99)

    def _dock(self, msg):
        self.docking = msg.data
        if msg.data:
            self.drive_pub.publish(String(data='SEARCH'))
            self.after(0.3, self._dock_end)

    def _dock_end(self):
        if self.docking:
            found = self.visible and self.in_front()
            if found:
                self.pose = self.dock
            self.drive_pub.publish(String(data='DONE' if found else 'IDLE'))
        self.docking = False

    def kidnapped(self, astray):
        """Carry it off: the scan does not fit any more, and localization_manager sees it."""
        self.astray = astray
        self.lost_pub.publish(Empty())
        self._recover(None, Trigger.Response())

    def _recover(self, _request, response):
        response.success = not self.matching
        if not self.matching:
            self.matching = True
            self.matches += 1
            self.after(0.5, self._matched)
        return response

    def _matched(self):
        self.matching = False
        if self.knows:
            msg = PoseWithCovarianceStamped()
            x, y, yaw = self.pose
            msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
            msg.pose.pose.orientation.z = math.sin(yaw / 2.0)
            msg.pose.pose.orientation.w = math.cos(yaw / 2.0)
            self.pose_pub.publish(msg)
        self.action_pub.publish(String(data='commit' if self.knows else 'dock_search'))

    def _on_initialpose(self, msg):
        at = msg.pose.pose
        pose = (at.position.x, at.position.y, 2.0 * math.atan2(at.orientation.z, at.orientation.w))
        assert pose == pytest.approx(self.pose)
        self.astray = 0.0

    def _search(self, msg):
        self.searching = msg.data
        if msg.data:
            self.searches += 1
            self.after(self.search_takes, self._search_end)

    def _search_end(self):
        if self.searching:
            if self.findable:
                x, y, yaw = self.dock
                self.pose = (x + 0.85 * math.cos(yaw), y + 0.85 * math.sin(yaw), yaw)
            self.search_pub.publish(String(data='FOUND' if self.findable else 'NOTHING'))
        self.searching = False

    def _on_twist(self, msg):
        self.speed = msg.linear.x

    def _step(self):
        now = time.time()
        due = [what for when, what in self.later if when <= now]
        self.later = [item for item in self.later if item[0] > now]
        for what in due:
            what()
        x, y, yaw = self.pose
        dx, dy = (0.02 * self.speed * f(yaw) for f in (math.cos, math.sin))
        if self.stuck:
            self.turned += dx
        elif self.speed:
            self.wedged += min(0.02 * self.speed, 0.0)
            x, y = x + dx, y + dy
            self.pose = (x, y, yaw)
        self.sent.append((now + self.ahead, self.astray))
        for parent, child, pose, ahead in (
                ('odom', 'base_footprint', (x + self.turned, y, yaw), 0.0),
                ('map', 'odom', (self.astray - self.turned, 0.0, 0.0), self.ahead)):
            t = TransformStamped()
            t.header.stamp = (self.get_clock().now() + Duration(seconds=ahead)).to_msg()
            t.header.frame_id, t.child_frame_id = parent, child
            t.transform.translation.x, t.transform.translation.y = pose[:2]
            t.transform.rotation.z = math.sin(pose[2] / 2.0)
            t.transform.rotation.w = math.cos(pose[2] / 2.0)
            self.tf.sendTransform(t)
        battery = BatteryState()
        battery.percentage = self.level
        battery.power_supply_status = (
            BatteryState.POWER_SUPPLY_STATUS_CHARGING
            if self.contact and math.dist((x, y), self.dock[:2]) < 0.02
            else BatteryState.POWER_SUPPLY_STATUS_DISCHARGING)
        self.battery_pub.publish(battery)
        drivers = [n for n, on in (
            ('planner', self.job in ('cleaning', 'stopping')), ('nav2', self.nav_runs),
            ('dock_drive', self.docking), ('dock_cycle', self.speed != 0.0),
            ('dock_search', self.searching)) if on]
        if len(drivers) > 1:
            self.clash.append(drivers)


class Bench:

    def __init__(self, pose, **parameters):
        args = []
        for name, value in dict(FAST, **parameters).items():
            args += ['-p', f'dock_cycle:{name}:={value}']
        # a domain of its own: colcon tests the packages in parallel
        rclpy.init(args=['--ros-args', *args], domain_id=92)
        self.world, self.cycle, self.node = World(pose), DockCycle(), Node('bench')
        self.states = []
        self.node.create_subscription(
            String, '/dock_cycle/status',
            lambda m: self.states.append(json.loads(m.data)), LATCHED)
        self.executor = SingleThreadedExecutor()
        for node in (self.world, self.cycle, self.node):
            self.executor.add_node(node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()

    def call(self, name):
        client = self.node.create_client(Trigger, f'/dock_cycle/{name}')
        assert client.wait_for_service(timeout_sec=5.0)
        future = client.call_async(Trigger.Request())
        assert self.wait(future.done)
        return future.result().success

    @staticmethod
    def wait(condition, timeout=10.0):
        end = time.time() + timeout
        while time.time() < end:
            if condition():
                return True
            time.sleep(0.02)
        return False

    def reach(self, state, reason=None):
        return self.wait(lambda: self.states and self.states[-1]['state'] == state
                         and reason in (None, self.states[-1]['reason_code']))

    def close(self):
        self.executor.shutdown(timeout_sec=2.0)
        for node in (self.world, self.cycle, self.node):
            node.destroy_node()
        rclpy.shutdown()
        self.thread.join(timeout=5.0)


@pytest.fixture
def bench():
    made = []

    def make(pose, **parameters):
        made.append(Bench(pose, **parameters))
        return made[-1]
    yield make
    clash = [b.world.clash for b in made]
    while made:
        made.pop().close()
    # flake8 forks its workers in this process later on. They crash, and the
    # test hangs, if the rest of these nodes is collected in one of them.
    gc.collect()
    assert not any(clash), 'two of them drove the robot at once: %s' % clash


def test_low_battery_sends_it_home_and_back_to_the_same_job(bench):
    b = bench(DOCKED)
    assert b.reach('docked', '')
    assert b.call('start') and b.reach('cleaning')
    assert b.world.calls == ['start'] and b.world.pose[0] < -0.34
    b.world.pose = FLOOR
    b.world.level = 0.15
    assert b.reach('returning', 'LOW_BATTERY') and b.reach('docking', 'LOW_BATTERY')
    assert b.reach('docked', 'CHARGING_TO_RESUME')
    time.sleep(0.5)
    assert not b.call('start')                  # not yet
    b.world.level = 0.81
    assert b.reach('undocking') and b.reach('cleaning')
    assert b.world.calls == ['start', 'pause', 'resume']
    b.world.say('done')
    assert b.reach('docked', '')                # and now it stays there
    time.sleep(0.5)
    assert b.states[-1]['state'] == 'docked' and b.world.calls[-1] != 'start'
    assert b.call('start') and b.reach('cleaning')
    assert b.world.calls[-1] == 'start'


def test_home_by_command_waits_for_start(bench):
    b = bench(FLOOR)
    assert b.call('start') and b.reach('cleaning') and not b.call('start')
    assert b.call('dock') and b.call('dock')     # the second changes nothing
    assert b.reach('docked', '') and b.world.goals == 1
    time.sleep(0.5)
    assert b.states[-1]['state'] == 'docked'    # although the battery is full
    assert b.call('start') and b.reach('cleaning')
    assert b.world.calls[-1] == 'resume'
    b.world.level = 0.15                        # and the same when it goes by itself
    assert b.reach('docked', 'CHARGING_TO_RESUME') and b.call('dock')
    b.world.level = 0.9
    assert b.reach('docked', '')
    time.sleep(0.5)
    assert b.states[-1]['state'] == 'docked'


def test_sent_home_just_after_somebody_took_it_out_of_the_dock(bench):
    b = bench(DOCKED)
    assert b.reach('docked', '')
    b.world.pose = FLOOR                        # it notices this a second later
    assert b.call('dock')
    assert b.reach('returning', 'DOCK_REQUESTED') and b.reach('docked', '')
    b.world.pose = FLOOR                        # taken out, and nobody said anything
    assert b.wait(lambda: b.states[-1]['state'] not in ('docked', 'returning'))
    time.sleep(0.5)
    assert b.states[-1]['state'] == 'waiting' and b.world.goals == 1


def test_it_tries_again_and_says_when_it_gives_up(bench):
    b = bench(FLOOR)
    b.world.blocked, b.world.findable = True, False
    assert b.call('dock') and b.reach('searching', 'DOCK_UNREACHABLE')
    assert b.world.goals == 3 and b.world.matches == 1          # after the first
    assert b.reach('error', 'DOCK_NOT_FOUND') and b.world.searches == 1
    b.world.blocked, b.world.visible = False, False
    assert b.call('dock') and b.reach('returning', 'DOCK_NOT_FOUND')
    b.world.visible = True                      # seen at the second attempt
    assert b.reach('docked') and b.world.goals == 5 and b.world.searches == 1
    # in the bay, but without current: out and in again
    b.world.contact = False
    assert b.reach('docked') and b.call('start') and b.reach('cleaning')
    assert b.call('dock') and b.reach('undocking', 'NO_CHARGE')
    b.world.contact = True
    assert b.reach('docked')


def test_a_kidnapped_robot_gets_its_pose_and_goes_on(bench):
    b = bench(FLOOR)
    b.world.ahead = 1.5                         # as AMCL does, by 5 s
    time.sleep(0.5)
    assert b.call('start') and b.reach('cleaning')
    b.world.kidnapped(2.0)
    assert b.reach('recovering', 'LOCALIZATION_LOST') and b.reach('cleaning')
    assert b.world.calls == ['start', 'pause', 'resume'] and b.world.searches == 0
    assert b.world.began == [0.0, 0.0]          # the planner never saw the old pose
    assert b.call('dock') and b.reach('returning')
    b.world.kidnapped(2.0)                      # and the same on the way home
    assert b.reach('recovering') and b.reach('returning') and b.reach('docked', '')


def test_taken_out_of_the_dock_it_does_not_think_that_it_is_in_there(bench):
    b = bench(DOCKED)
    assert b.reach('docked', '')
    b.world.pose = FLOOR
    b.world.kidnapped(2.0)                      # the world checks what AMCL is told
    assert b.call('dock') and b.reach('returning') and b.reach('docked', '')


def test_a_robot_that_stays_lost_looks_for_the_dock_and_then_knows(bench):
    b = bench(FLOOR)
    assert b.call('start') and b.reach('cleaning')
    b.world.knows, b.world.level = False, 0.5
    b.world.kidnapped(2.0)
    assert b.reach('searching', 'LOCALIZATION_LOST') and b.reach('docked', 'CHARGING_TO_RESUME')
    assert b.wait(lambda: b.world.astray == 0.0)
    assert b.world.goals == 0 and b.world.searches == 1
    b.world.level = 0.9
    assert b.reach('cleaning') and b.world.calls == ['start', 'pause', 'resume']
    # lost while it waits on the floor: nothing happens before the next command
    assert b.call('pause') and b.reach('paused')
    b.world.kidnapped(-1.0)
    time.sleep(1.0)
    assert b.states[-1]['state'] == 'paused' and b.world.searches == 1
    b.world.ahead = 2.5                         # longer than it takes to drive out
    time.sleep(0.1)
    assert b.call('start') and b.reach('searching') and b.reach('cleaning')
    assert b.world.began[-1] == 0.0


def test_it_may_learn_its_pose_while_it_looks_for_the_dock(bench):
    b = bench(FLOOR, locate_again_s=0.5)
    b.world.search_takes = 30.0
    assert b.call('start') and b.reach('cleaning')
    b.world.knows = False
    b.world.kidnapped(2.0)
    assert b.reach('searching') and b.wait(lambda: b.world.matches >= 3)
    b.world.knows = True                        # from here one scan is enough
    assert b.reach('cleaning') and b.world.calls == ['start', 'pause', 'resume']
    assert not b.world.searching and b.world.searches == 1


def test_an_unclear_answer_does_not_make_it_lost(bench):
    b = bench(FLOOR)
    b.world.knows, b.world.visible = False, False
    assert b.call('dock') and b.reach('recovering')     # no dock: is the pose right?
    b.world.visible = True
    assert b.reach('docked') and b.world.matches == 1   # it can't tell, and tries again
    assert b.world.goals == 2 and b.world.searches == 0


def test_a_dock_that_was_moved_is_found_and_remembered(bench):
    b = bench(FLOOR)
    b.world.dock = (-4.0, 1.95, -math.pi / 2)   # its bay opens towards -y now
    assert b.call('dock') and b.reach('searching', 'DOCK_NOT_FOUND')
    assert b.world.matches == 1
    assert b.reach('docked', '') and b.world.pose == b.world.dock and b.world.goals == 3
    assert b.call('start') and b.reach('cleaning')
    b.world.pose = FLOOR
    assert b.call('dock') and b.reach('docked', '')
    assert b.world.goals == 4 and b.world.searches == 1


def test_it_backs_out_when_it_is_wedged(bench):
    b = bench(FLOOR, max_tries=1)
    b.world.wedged = 0.15
    assert b.call('dock') and b.reach('docked')
    assert b.world.goals == 2 and not b.call('pause')
    assert {s['state'] for s in b.states} <= {'waiting', 'returning', 'docking', 'docked'}
    b.world.pose, b.world.wedged = FLOOR, 99.0      # not with Nav2
    assert b.wait(lambda: b.states[-1]['state'] == 'waiting')
    assert b.call('dock') and b.wait(lambda: b.world.searches == 1, 30.0)
    assert b.reach('docked')


def test_commands_on_the_way(bench):
    b = bench(FLOOR)
    assert b.call('start') and b.reach('cleaning')
    assert b.call('dock') and b.reach('returning')
    assert b.call('pause') and b.reach('paused')
    goals = b.world.goals
    time.sleep(0.7)
    assert not b.world.nav_runs and b.world.goals == goals
    assert b.call('dock') and b.reach('docking')
    assert b.call('start') and b.reach('cleaning') and b.world.calls[-1] == 'resume'
    assert b.call('stop') and b.reach('cancelled')
    time.sleep(0.5)
    assert b.states[-1]['state'] == 'cancelled'


@pytest.mark.parametrize('astray', [-0.6, 0.3])
def test_out_of_the_bay_although_the_map_is_wrong(bench, astray):
    b = bench(DOCKED)
    b.world.astray = astray
    assert b.reach('docked') and b.call('start') and b.reach('cleaning')
    assert -1.3 < b.world.pose[0] < -0.34


def test_stuck_in_the_bay_is_an_error(bench):
    b = bench(DOCKED)
    b.world.stuck = True
    assert b.reach('docked') and b.call('start') and b.reach('error', 'DOCK_EXIT_BLOCKED')
    time.sleep(0.5)
    assert b.states[-1]['state'] == 'error' and b.world.speed == 0.0
    assert b.call('dock') and b.reach('docked')     # it still is
    b.world.stuck = False
    assert b.call('start') and b.reach('cleaning')


def test_planner_started_by_somebody_else_in_the_dock(bench):
    b = bench(DOCKED)
    assert b.reach('docked')
    b.world.say('cleaning')
    assert b.reach('undocking') and b.reach('cleaning')
    assert b.world.calls == ['pause', 'resume'] and b.world.pose[0] < -0.34


def test_a_planner_that_does_not_let_go_is_an_error(bench):
    b = bench(FLOOR)
    assert b.call('start') and b.reach('cleaning')
    b.world.hangs = True
    assert b.call('dock') and b.reach('stopping') and b.reach('error', 'PLANNER_NOT_ANSWERING')
    time.sleep(0.5)
    assert b.states[-1]['state'] == 'error' and b.world.goals == 0
    b.world.say('paused')                       # it did in the end
    assert b.call('dock') and b.reach('docked', '')


def test_left_on_the_floor_with_a_low_battery(bench):
    b = bench(FLOOR, idle_timeout_s=1.0)
    b.world.level = 0.1
    assert b.reach('waiting') and b.reach('returning', 'LOW_BATTERY') and b.reach('docked')
