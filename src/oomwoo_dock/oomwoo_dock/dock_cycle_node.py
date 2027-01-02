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
Take the robot from its dock to the cleaning job and back.

The coverage planner cleans, Nav2 drives, dock_drive finds the dock and reverses
in. None of them knows about the battery or about each other. This node hands
the robot from one to the next, so that only one of them drives at a time:

  CLEANING   the planner has the robot; watch the battery and the job
  PAUSING    wait until the planner says that Nav2 has let go of the robot
  RETURNING  Nav2 drives to a point in front of the dock, tail towards it
  DOCKING    dock_drive reverses in; it counts once the battery is charging
  DOCKED     charge, and go back to an interrupted job when there is enough
  LEAVING    drive straight out of the bay, where Nav2 can't plan
  STARTING   resume the job, or start a new one
  LOST       stand still until localization_manager has found the pose on the map
  SEARCHING  it has not: dock_search drives around until it sees the dock's beacon
  IDLE       on the floor with nothing to do
  ERROR      gave up; ~/start, ~/dock and ~/stop still work

It goes home when the job is done, when the battery is low, and on ~/dock. Only
a job that a low battery or a lost pose interrupted goes on by itself.

After a first try to get home that failed it has its pose looked up anew, and after
the last one it looks for the dock, which somebody may have moved. In the dock a
robot that was lost knows where it is, and one that was not knows where the dock
is now. A lost robot that looks for its dock asks for its pose again on the way.

  services    ~/start ~/pause ~/dock ~/stop      std_srvs/Trigger
  publishes   ~/status           std_msgs/String  (latched JSON with the fields of
                                                   SOFTWARE_INTERFACES.md, for the
                                                   whole robot: see cycle_status)
  publishes   dock_drive/enable  std_msgs/Bool
  publishes   dock_search/enable std_msgs/Bool
  publishes   cmd_vel            geometry_msgs/Twist  (only while LEAVING)
  publishes   initialpose        geometry_msgs/PoseWithCovarianceStamped
                                                  (in the dock, if it was lost)
  subscribes  initialpose        (anybody's: TF shows the new pose some time later)
  subscribes  coverage_planner/status  std_msgs/String
  subscribes  battery_state      sensor_msgs/BatteryState
  subscribes  dock_drive/state   std_msgs/String
  subscribes  dock_search/state  std_msgs/String
  subscribes  localization_lost  std_msgs/Empty
  subscribes  localization_manager/recovery_action  std_msgs/String
  looks up    TF global_frame, odom_frame -> robot_base_frame
  srv clnt    coverage_planner/start pause resume cancel  std_srvs/Trigger
  srv clnt    localization_manager/recover                std_srvs/Trigger
  action clnt navigate_to_pose   nav2_msgs/NavigateToPose
"""

import json
import math

from geometry_msgs.msg import PoseWithCovarianceStamped, Twist

from nav2_msgs.action import NavigateToPose

import rclpy
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile

from sensor_msgs.msg import BatteryState

from std_msgs.msg import Bool, Empty, String

from std_srvs.srv import Trigger

from tf2_ros import Buffer, TransformException, TransformListener

DEFAULTS = {
    'global_frame': 'map',
    'odom_frame': 'odom',
    'robot_base_frame': 'base_footprint',
    # The dock's MOUTH in the map, yaw pointing INTO the bay: the frame the
    # detector fits. These are for kitchen_dining's vacuum_dock.
    'dock_x': -2.11,
    'dock_y': -0.5,
    'dock_yaw_deg': 180.0,
    'approach_m': 0.80,           # Nav2 stops with the robot this far from the mouth
    'seat_m': 0.05,               # the robot in the dock: this far into the bay
    'leave_m': 0.35,              # out of the bay: this far from the mouth
    'leave_speed': 0.10,
    'low_battery': 0.20,          # go home below this
    'resume_battery': 0.80,       # go back to an interrupted job above this
    'max_tries': 3,               # to get home, before giving up
    'retry_s': 5.0,               # between two goals that Nav2 could not reach
    'stuck_s': 12.0,              # so long on one spot on the way home: back out
    'back_m': 0.20,
    'planner_timeout_s': 15.0,
    'return_timeout_s': 300.0,
    'dock_timeout_s': 180.0,
    'locate_timeout_s': 60.0,
    'locate_again_s': 20.0,       # while it looks for the dock: ask for the pose again
    'search_timeout_s': 1800.0,
    'charge_timeout_s': 5.0,      # from standing in the dock to the first current, or
                                  # from standing outside to the last
    'idle_timeout_s': 60.0,       # left on the floor with a low battery: go home
}
CHARGING = (BatteryState.POWER_SUPPLY_STATUS_CHARGING,
            BatteryState.POWER_SUPPLY_STATUS_FULL)
BUSY = ('cleaning', 'recovering', 'stopping')       # the planner has the robot
SUCCEEDED = 4                                       # action_msgs/GoalStatus


class DockCycle(Node):
    """Hand the robot over between the planner, Nav2 and the docking driver."""

    def __init__(self) -> None:
        """Set up parameters, interfaces and the state machine."""
        super().__init__('dock_cycle')
        for name, default in DEFAULTS.items():
            self.declare_parameter(name, default)
        self.state = 'IDLE'
        self.reason = ''              # reason_code of ~/status
        self.entered = None           # when the state began
        self.after = None             # what PAUSING and LEAVING lead to
        self.tries = 0                # failed ones on this way home
        self.go_on = False            # the job goes on by itself after charging
        self.job = {'state': 'waiting', 'reason_code': '', 'message': 'waiting',
                    'recoverable': True, 'source': 'dock_cycle'}    # until it reports
        self.battery = None
        self.drive_state = None       # dock_drive's last word in this attempt
        self.done_t = None            # when it said that the robot is in
        self.charged_t = None         # when it was last seen charging
        self.home_t = None            # when it was last sent home while in the dock
        self.search_state = None      # dock_search's
        self.lost = False             # the scan does not fit the map at AMCL's pose
        self.unsure = False           # localization_manager is looking for a better one
        self.asked_t = None           # when it was asked last
        self.settled_t = None         # when TF shows the pose that AMCL was told
        self.seek = False             # Nav2 did not get it to the dock: look for it
        self.search_due = False       # once Nav2 has let go of the robot
        self.dock = (self._p('dock_x'), self._p('dock_y'),
                     math.radians(self._p('dock_yaw_deg')))
        self.goal = None              # Nav2's handle
        self.goal_due = None          # when to send the next one
        self.nav_end = None           # done when Nav2 has let go of the robot
        self.still = None             # (x, y) and since when the robot is there
        self.backed = 0               # times it had to back out in this try
        self.left = None              # where LEAVING or BACKING began, by odometry
        self.goal_seq = 0             # answers to older goals are ignored
        self.status = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        latched = QoSProfile(
            depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(String, '~/status', latched)
        self.enable_pub = self.create_publisher(Bool, 'dock_drive/enable', 10)
        self.search_pub = self.create_publisher(Bool, 'dock_search/enable', 10)
        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.pose_pub = self.create_publisher(
            PoseWithCovarianceStamped, 'initialpose', 10)
        self.create_subscription(
            String, 'coverage_planner/status', self._on_job, latched)
        self.create_subscription(BatteryState, 'battery_state', self._on_battery, 10)
        self.create_subscription(String, 'dock_drive/state', self._on_drive, 10)
        self.create_subscription(String, 'dock_search/state', self._on_search, 10)
        self.create_subscription(Empty, 'localization_lost', self._on_lost, 10)
        self.create_subscription(
            String, 'localization_manager/recovery_action', self._on_recovery, 10)
        self.create_subscription(
            PoseWithCovarianceStamped, 'initialpose', self._settle, 10)
        self.locate = self.create_client(Trigger, 'localization_manager/recover')
        self.planner = {
            name: self.create_client(Trigger, 'coverage_planner/' + name)
            for name in ('start', 'pause', 'resume', 'cancel')}
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.create_service(Trigger, '~/start', self._on_start)
        self.create_service(Trigger, '~/pause', self._on_pause)
        self.create_service(Trigger, '~/dock', self._on_dock)
        self.create_service(Trigger, '~/stop', self._on_stop)
        self.create_timer(0.1, self._tick)

    def _p(self, name):
        return self.get_parameter(name).value

    # ------------------------------------------------------- what the robot says
    def _on_job(self, msg: String) -> None:
        self.job = json.loads(msg.data)

    def _on_battery(self, msg: BatteryState) -> None:
        self.battery = msg
        if self._charging():
            self.charged_t = self.get_clock().now()

    def _on_drive(self, msg: String) -> None:
        self.drive_state, self.done_t = msg.data, self.get_clock().now()

    def _on_search(self, msg: String) -> None:
        self.search_state = msg.data

    def _on_lost(self, _msg: Empty) -> None:
        """Stop what needs the pose: the scan does not fit the map there."""
        self.lost = self.unsure = True
        if self.state in ('CLEANING', 'STARTING'):
            self.go_on = True
            self._halt('pause', 'job', 'LOCALIZATION_LOST')
        elif self.state in ('RETURNING', 'BACKING'):
            self._let_go()
            self._enter('LOST', self.reason)

    def _on_recovery(self, msg: String) -> None:
        """Take the answer: AMCL gets a new pose, or no place is clearly the right one."""
        self.unsure = False
        if msg.data == 'commit':
            self.lost = False
            self._settle()

    def _settle(self, _msg=None) -> None:
        """
        Note when TF will show the pose that AMCL has just been given.

        AMCL dates map -> odom into the future, by its transform_tolerance, and the
        latest pose in TF is made with the transform for now. So the old pose goes
        on until the transforms that AMCL has already sent are used up.
        """
        now = self.get_clock().now()
        try:
            last = rclpy.time.Time.from_msg(self.tf_buffer.lookup_transform(
                self._p('global_frame'), self._p('odom_frame'),
                rclpy.time.Time()).header.stamp, now.clock_type)
        except TransformException:
            last = now
        ahead = min(max((last - now).nanoseconds * 1e-9, 0.0), 10.0)
        self.settled_t = now + rclpy.duration.Duration(seconds=ahead + 0.5)

    def _charging(self) -> bool:
        return self.battery is not None and self.battery.power_supply_status in CHARGING

    def _level(self) -> float:
        """Return the state of charge, 1.0 as long as nobody reports it."""
        if self.battery is None or math.isnan(self.battery.percentage):
            return 1.0
        return self.battery.percentage

    def _low(self) -> bool:
        return self._level() < self._p('low_battery')

    def _pose(self, frame='global_frame'):
        """Return the robot's (x, y, yaw) in that frame, None if TF has none."""
        try:
            t = self.tf_buffer.lookup_transform(
                self._p(frame), self._p('robot_base_frame'), rclpy.time.Time()).transform
        except TransformException:
            return None
        return (t.translation.x, t.translation.y,
                2.0 * math.atan2(t.rotation.z, t.rotation.w))

    def _at_dock(self):
        """Return (depth, lateral, heading) in the dock's frame, None without a pose."""
        pose = self._pose()
        if pose is None or self.lost or self.unsure:
            return None
        x, y, yaw = self.dock
        dx, dy = pose[0] - x, pose[1] - y
        return (math.cos(yaw) * dx + math.sin(yaw) * dy,
                math.cos(yaw) * dy - math.sin(yaw) * dx,
                math.remainder(pose[2] - yaw, 2.0 * math.pi))

    def _in_bay(self) -> bool:
        """Return True if it has to drive straight out before Nav2 can plan."""
        at = self._at_dock()
        return self._charging() or (
            at is not None and at[0] > 0.1 - self._p('leave_m')
            and abs(at[1]) < 0.1 and math.cos(at[2]) < -0.8)

    # ------------------------------------------------------------------ commands
    def _on_start(self, _request, response):
        """Clean: go on with the job that waits, or begin a new one."""
        if self.state in ('CLEANING', 'STARTING') or self.after == 'job':
            return self._answer(response, False, 'already cleaning')
        if self._low():
            return self._answer(response, False, 'the battery is low')
        if self.state in ('LOST', 'SEARCHING'):
            self.go_on = True
            return self._answer(response, True, 'starting when it knows where it is')
        self._let_go()
        self._work()
        return self._answer(response, True, 'starting')

    def _on_pause(self, _request, response):
        """Stop right here and keep the job."""
        if self.state in ('IDLE', 'DOCKED', 'ERROR'):
            return self._answer(response, False, 'nothing to pause')
        self._halt('pause', 'idle', 'PAUSE_REQUESTED')
        return self._answer(response, True, 'pausing')

    def _on_dock(self, _request, response):
        """Go home and stay there. A running job is paused; ~/start goes on with it."""
        self.go_on = False
        if self.state == 'ERROR' and self._charging():
            self._enter('DOCKED')               # it did not get out
        elif self.state == 'DOCKED':
            self.home_t = self.get_clock().now()        # if it still is there
        elif self.after != 'home' and self.state not in (
                'RETURNING', 'BACKING', 'DOCKING', 'LOST', 'SEARCHING'):
            self._go_home('DOCK_REQUESTED')
        return self._answer(response, True, 'going to the dock, or there')

    def _on_stop(self, _request, response):
        """End the job and stay here."""
        self.go_on = False
        if self.state == 'DOCKED':
            self._call('cancel')
        else:
            self._halt('cancel', 'idle', 'CANCEL_REQUESTED')
        return self._answer(response, True, 'stopping')

    def _answer(self, response, success, message):
        response.success, response.message = success, message
        self.get_logger().info('command: ' + message)
        return response

    # ----------------------------------------------------------------- hand-overs
    def _enter(self, state, reason='', after=None) -> None:
        if state != self.state:
            self.get_logger().info('%s -> %s %s' % (self.state, state, reason))
        self.state, self.reason, self.after = state, reason, after
        self.left = self.still = None
        self.entered = self.get_clock().now()

    def _for(self) -> float:
        """Return the seconds in this state."""
        return self._since(self.entered)

    def _since(self, t) -> float:
        return (self.get_clock().now() - t).nanoseconds * 1e-9

    def _call(self, name) -> None:
        self.planner[name].call_async(Trigger.Request())

    def _let_go(self) -> None:
        """Stop whatever this node has driving the robot."""
        self.goal_seq += 1
        if self.goal is not None:
            self.goal.cancel_goal_async()
            self.goal = None
        if self.state == 'DOCKING':
            self.enable_pub.publish(Bool(data=False))
        if self.state == 'SEARCHING':
            self.search_pub.publish(Bool(data=False))
        if self.state in ('LEAVING', 'BACKING'):
            self.cmd_pub.publish(Twist())

    def _halt(self, command, after, reason) -> None:
        """Stop; PAUSING waits until the planner has let go of the robot, too."""
        self._let_go()
        self._call(command)
        self._enter('PAUSING', reason, after)

    def _go_home(self, reason) -> None:
        self.tries, self.backed, self.seek = 0, 0, False
        self._halt('pause', 'home', reason)

    def _return(self, reason, wait=0.0) -> None:
        """Have Nav2 drive to the point in front of the dock, or dock_search find it."""
        if self._in_bay():
            self._enter('LEAVING', reason, 'home')
        elif self.unsure or self._late():
            self._enter('LOST', reason)
        elif self.lost or self.seek:
            self._enter('SEARCHING', reason)
            self.search_due = True
        else:
            self._enter('RETURNING', reason)
            self.goal_due = self.get_clock().now() + rclpy.duration.Duration(seconds=wait)

    def _try_again(self, problem) -> None:
        self._let_go()
        self.tries, self.backed = self.tries + 1, 0
        left = self._p('max_tries') - self.tries
        self.get_logger().warn('%s, %d tries left' % (problem, left))
        if self.tries == 1 and not self.seek and problem != 'NO_CHARGE' and self._ask():
            self._enter('LOST', problem)        # it may not be where it thinks it is
        elif left > 0:
            self._return(problem, self._p('retry_s'))
        elif self.seek or problem == 'NO_CHARGE':
            self._enter('ERROR', problem)
        else:
            self.tries, self.seek = 0, True     # the dock may not be where it was
            self._return(problem)

    def _ask(self) -> bool:
        """Have localization_manager match a scan with the map. It answers later."""
        if not self.locate.service_is_ready():
            return False
        self.unsure, self.asked_t = True, self.get_clock().now()
        self.locate.call_async(Trigger.Request())
        return True

    def _locate(self) -> None:
        """In the bay: now it knows where it is, or where the dock is."""
        seat, (x, y, yaw) = self._p('seat_m'), self.dock
        if self.lost:
            msg = PoseWithCovarianceStamped()
            msg.header.frame_id = self._p('global_frame')
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.pose.pose.position.x = x + seat * math.cos(yaw)
            msg.pose.pose.position.y = y + seat * math.sin(yaw)
            msg.pose.pose.orientation.z = math.sin((yaw + math.pi) / 2.0)
            msg.pose.pose.orientation.w = math.cos((yaw + math.pi) / 2.0)
            msg.pose.covariance[0] = msg.pose.covariance[7] = 0.02 ** 2
            msg.pose.covariance[35] = 0.03 ** 2
            self.pose_pub.publish(msg)
            self._settle()
        elif self.seek and self._pose() is not None:
            x, y, yaw = self._pose()            # tail first: the bay runs backwards
            self.dock = (x + seat * math.cos(yaw), y + seat * math.sin(yaw), yaw + math.pi)
            self.get_logger().warn(
                'the dock has moved: its mouth is at (%.2f, %.2f), %.0f deg'
                % (*self.dock[:2], math.degrees(math.remainder(self.dock[2], 2 * math.pi))))
        self.lost = self.unsure = self.seek = False

    def _late(self) -> bool:
        """Return True as long as TF still shows the pose from before the last one."""
        return self.settled_t is not None and self.get_clock().now() < self.settled_t

    def _work(self) -> None:
        """Give the robot to the planner."""
        if self._in_bay():
            self._enter('LEAVING', '', 'job')
        elif self.lost or self.unsure or self._late():      # first find out where it is
            self.go_on = True
            self._return('LOCALIZATION_LOST')
        else:
            self._call('resume' if self.job['state'] == 'paused' else 'start')
            self._enter('STARTING')

    # --------------------------------------------------------------------- Nav2
    def _send_goal(self) -> None:
        x, y, yaw = self.dock
        out = self._p('approach_m')
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = self._p('global_frame')
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = x - out * math.cos(yaw)
        goal.pose.pose.position.y = y - out * math.sin(yaw)
        # tail to the dock: that is where the receivers for its beacon are
        goal.pose.pose.orientation.z = math.sin((yaw + math.pi) / 2.0)
        goal.pose.pose.orientation.w = math.cos((yaw + math.pi) / 2.0)
        self.goal_seq += 1
        seq = self.goal_seq
        self.nav.send_goal_async(goal).add_done_callback(
            lambda future: self._on_goal(future.result(), seq))

    def _on_goal(self, handle, seq) -> None:
        if seq != self.goal_seq:                # changed its mind in the meantime
            if handle.accepted:
                handle.cancel_goal_async()
        elif not handle.accepted:
            self._try_again('DOCK_UNREACHABLE')
        else:
            self.goal, self.nav_end = handle, handle.get_result_async()
            self.nav_end.add_done_callback(
                lambda future: self._on_arrival(future.result().status, seq))

    def _on_arrival(self, status, seq) -> None:
        if seq != self.goal_seq:
            return
        self.goal = None
        if status != SUCCEEDED:
            self._try_again('DOCK_UNREACHABLE')
            return
        self._dock()

    def _dock(self) -> None:
        self.drive_state = None
        self.enable_pub.publish(Bool(data=True))
        self._enter('DOCKING', self.reason)

    # ------------------------------------------------------------------- states
    def _tick(self) -> None:
        if self.entered is None:
            self._enter('IDLE')
        getattr(self, '_' + self.state.lower())()
        status = cycle_status(self)
        if status != self.status:
            self.status = status
            self.status_pub.publish(String(data=json.dumps(status)))

    def _idle(self) -> None:
        if self._charging():                    # it woke up there, or was put there
            if self.lost:
                self._locate()
            self._enter('DOCKED')
        elif self.job['state'] in BUSY:         # started at the planner itself
            self._enter('CLEANING')
        elif self._low() and self._for() > self._p('idle_timeout_s'):
            self._go_home('LOW_BATTERY')

    def _error(self) -> None:
        helped = self._charging() and self.reason != 'DOCK_EXIT_BLOCKED'
        if helped or self.job['state'] in ('cleaning', 'recovering'):
            self._idle()

    def _cleaning(self) -> None:
        if self._low():
            self.go_on = self.job['state'] in BUSY
            self._go_home('LOW_BATTERY')
        elif self.job['state'] == 'done':
            self._go_home('JOB_DONE')
        elif self.job['state'] not in BUSY:     # paused or cancelled at the planner
            self._enter('IDLE')

    def _pausing(self) -> None:
        if self.job['state'] not in BUSY:
            if self.after == 'home':
                self._return(self.reason)
            elif self.after == 'job':
                self._work()
            else:
                self._enter('IDLE')
        elif self._for() > self._p('planner_timeout_s'):
            self._enter('ERROR', 'PLANNER_NOT_ANSWERING')

    def _returning(self) -> None:
        if self.goal_due is not None:
            if self.get_clock().now() >= self.goal_due and self.nav.server_is_ready():
                self.goal_due = None
                self._send_goal()
        elif self._stuck():
            self._back_out()
        if self._for() > self._p('return_timeout_s'):
            self._try_again('DOCK_UNREACHABLE')

    def _stuck(self) -> bool:
        pose, now = self._pose(), self.get_clock().now()
        if pose is None:
            return False
        if self.still is None or math.dist(pose[:2], self.still[0]) > 0.05:
            self.still = pose[:2], now
        return self._since(self.still[1]) > self._p('stuck_s')

    def _back_out(self) -> None:
        """
        Free a robot that is wedged between furniture.

        Nav2 would push on, and its own recoveries do not move a robot that
        touches something.
        """
        if self.backed == 3:
            self._try_again('DOCK_UNREACHABLE')
            return
        self.backed += 1
        self._let_go()
        self._enter('BACKING', self.reason)

    def _backing(self) -> None:
        back, speed = self._p('back_m'), self._p('leave_speed')
        if not self._nav_gone():
            return
        twist = Twist()
        if self._way() < back and self._for() < 2.0 + 2.0 * back / speed:
            twist.linear.x = -speed
        self.cmd_pub.publish(twist)
        if not twist.linear.x:
            self._return(self.reason)

    def _nav_gone(self) -> bool:
        """Return False while Nav2 is still stopping after a cancelled goal."""
        return self.nav_end is None or self.nav_end.done() or self._for() > 2.0

    def _way(self) -> float:
        """Return how far the robot has come in this state, by the odometry."""
        pose = self._pose('odom_frame')
        if pose is None:
            return 0.0
        self.left = self.left or pose
        return math.dist(pose[:2], self.left[:2])

    def _lost(self) -> None:
        if self.unsure:
            if self._for() > self._p('locate_timeout_s'):
                self.unsure = False                         # nobody answers
            elif self.asked_t is None or self.asked_t < self.entered:
                self._ask()         # it says no if it is at it already, and it may not be
                self.asked_t = self.get_clock().now()
        elif not self._late():
            if self.go_on and not self._low():
                self._work()
            else:
                self._return(self.reason)

    def _searching(self) -> None:
        if self.search_due:
            if self._nav_gone():
                self.search_due, self.search_state = False, None
                self.search_pub.publish(Bool(data=True))
        elif self.search_state == 'FOUND':
            self._dock()
        elif self.search_state == 'NOTHING' or self._for() > self._p('search_timeout_s'):
            self._let_go()
            self._enter('ERROR', 'DOCK_NOT_FOUND')
        elif not (self.lost or self.unsure or self.seek):   # it knows where it is again
            self._let_go()
            self._enter('LOST', self.reason)
        elif self.lost and self._since(self.asked_t or self.entered) > self._p('locate_again_s'):
            self._ask()             # it has moved, and another scan may tell

    def _docking(self) -> None:
        if self.drive_state == 'DONE':
            if self.lost or self.seek:
                self._locate()
            if self._charging():
                self._enter('DOCKED')
            elif self._since(self.done_t) > self._p('charge_timeout_s'):
                self._try_again('NO_CHARGE')
        elif self.drive_state == 'IDLE' or self._for() > self._p('dock_timeout_s'):
            self._try_again('DOCK_NOT_FOUND')

    def _docked(self) -> None:
        if self.lost and self._charging():      # and not just taken out of the dock
            self._locate()
        if self.job['state'] in BUSY:           # started at the planner itself:
            self._halt('pause', 'job', '')      # it can't get out of the bay
        elif not self._charging():
            if self._since(self.charged_t) > self._p('charge_timeout_s'):
                if self.go_on:
                    self._try_again('NO_CHARGE')
                elif self.home_t is not None and self._since(self.home_t) < self._for() \
                        and (self.home_t - self.charged_t).nanoseconds > -2e9:
                    self._go_home('DOCK_REQUESTED')     # taken out, and sent home
                else:
                    self._enter('IDLE')
        elif self.go_on and self._level() >= self._p('resume_battery'):
            self._work()

    def _leaving(self) -> None:
        """Drive straight out; the odometry measures it, as AMCL can be wrong in the bay."""
        way = self._way()
        out, speed = self._p('seat_m') + self._p('leave_m'), self._p('leave_speed')
        twist = Twist()
        twist.linear.x = speed if way < out else 0.0
        if way >= out and not self._charging():
            self.cmd_pub.publish(twist)
            self._work() if self.after == 'job' else self._return(self.reason)
        elif self._for() > 2.0 * out / speed + self._p('charge_timeout_s'):
            self.cmd_pub.publish(Twist())       # the wheels don't turn, or they slip
            self._enter('ERROR', 'DOCK_EXIT_BLOCKED')
        else:
            self.cmd_pub.publish(twist)

    def _starting(self) -> None:
        if self.job['state'] in BUSY:
            self.go_on = False
            self._enter('CLEANING')
        elif self._for() > self._p('planner_timeout_s'):
            self._enter('ERROR', 'PLANNER_NOT_ANSWERING')


def cycle_status(cycle) -> dict:
    """
    Return the state of the whole robot, in the format of coverage_planner/status.

    As long as this node has nothing to do with it, the planner's status is the
    robot's. The other states come from here.
    """
    state = {'RETURNING': 'returning', 'BACKING': 'returning', 'DOCKING': 'docking',
             'DOCKED': 'docked', 'LEAVING': 'undocking',
             'LOST': 'recovering', 'SEARCHING': 'searching',
             'ERROR': 'error'}.get(cycle.state)
    if state is None or state != 'error' and cycle.job['state'] in BUSY:
        return cycle.job
    reason = cycle.reason
    if state == 'docked' and cycle.go_on:
        reason = 'CHARGING_TO_RESUME'
    elif state == 'recovering' or state == 'searching' and cycle.lost:
        reason = 'LOCALIZATION_LOST'
    return {'state': state, 'reason_code': reason,
            'message': '%s, battery at %.0f %%' % (state, 100.0 * cycle._level()),
            'recoverable': True, 'source': 'dock_cycle'}


def main(args=None) -> None:
    """Spin the cycle until shutdown."""
    rclpy.init(args=args)
    node = DockCycle()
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
