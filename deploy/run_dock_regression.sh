#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Headless regression of the whole dock cycle, CLI, CI-friendly: the robot
# leaves its dock, cleans, comes home when the battery is low, charges, goes on
# with the job, and comes home when the floor is done. Exits 0 iff it charged on
# the way, ended in the dock and cleaned >= 90%. No GUI/display required.
#
#   RUNS=3 ./run_dock_regression.sh                     # repeat it
#   ./run_dock_regression.sh executor:=nav2             # extra launch arguments
#
# Exit codes: 0 = all runs pass, 1 = a run failed, 2 = the job never started.
set -eo pipefail

source /opt/ros/jazzy/setup.bash
source /ros_ws/install/setup.bash
[ -f /overlay_ws/install/setup.bash ] && source /overlay_ws/install/setup.bash
[ -f "$HOME/oomwoo-dev/install/setup.bash" ] && source "$HOME/oomwoo-dev/install/setup.bash"
# charge three times as fast as the default, which only saves waiting
LAUNCH_ARGS="battery_charge_w:=120.0 ${LAUNCH_ARGS:-} $*"
# software GL is only forced headless; a gui:=true run keeps the host's GL
case " $LAUNCH_ARGS " in *" gui:=true"*|*" gui:=True"*) ;;
  *) export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe ;;
esac
# isolate DDS discovery so a co-running ROS graph can't interfere
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-77} ROS_LOCALHOST_ONLY=1

RUNS=${RUNS:-1}
LOG=${LOG:-/tmp/dock_regression.log}
REPORT_DIR=$(mktemp -d /tmp/dock_runs.XXXX)
WORST=0

for i in $(seq 1 "$RUNS"); do
  echo "[run] ($i/$RUNS) launching the headless dock cycle -> $LOG.$i"
  # A job started with & in a non-interactive shell inherits SIGINT ignored, and
  # ros2 launch only reacts to SIGINT when Python has a handler for it, so
  # without env --default-signal=INT the kill -INT below is ignored.
  # shellcheck disable=SC2086
  env --default-signal=INT \
    ros2 launch oomwoo_sim_support dock_cycle.launch.py $LAUNCH_ARGS \
    > "$LOG.$i" 2>&1 &
  LAUNCH_PID=$!
  trap 'kill -INT $LAUNCH_PID 2>/dev/null || true' EXIT

  set +e
  ros2 run oomwoo_sim_support dock_regression_runner --ros-args \
    -p use_sim_time:=true -p report_path:="$REPORT_DIR/run$i.json"
  CODE=$?
  set -e
  [ "$CODE" -gt "$WORST" ] && WORST=$CODE

  echo "[run] ($i/$RUNS) report:"
  cat "$REPORT_DIR/run$i.json" 2>/dev/null || true
  echo
  echo "[run] ($i/$RUNS) exit code: $CODE"

  kill -INT $LAUNCH_PID 2>/dev/null || true
  wait $LAUNCH_PID 2>/dev/null || true
  pkill -f "gz sim" 2>/dev/null || true
  sleep 5
done
echo "[run] overall exit: $WORST  (0 = PASS)"
exit $WORST
