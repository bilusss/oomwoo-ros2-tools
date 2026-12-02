#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# CI driver for the headless coverage regression, run INSIDE makerspet/oomwoo:jazzy-dev
# with this checkout mounted read-only at /src and a writable /out:
#   * builds this checkout's packages into /overlay_ws over the image's /ros_ws
#     (the regression wrappers source /overlay_ws when it exists, so the run
#     tests this checkout, not the image's copy);
#   * runs deploy/run_coverage_regression.sh (SIM_WORLD=test_room, the default)
#     or deploy/run_coverage_livingroom.sh (SIM_WORLD=living_room) once, with
#     executor:=$EXECUTOR and any $EXTRA_ARGS;
#   * a run whose measurement is invalid (exit 2: the cleaning job never started,
#     e.g. Nav2 did not come up, or the sim was unstable) is retried once.
# Leaves report.json, the launch log and the colcon log in /out. Exit code is the
# wrappers': 0 pass, 1 targets missed, 2 measurement invalid.
set -o pipefail
source /opt/ros/jazzy/setup.bash
source /ros_ws/install/setup.bash
mkdir -p /overlay_ws /out
cd /overlay_ws || exit 3
if ! colcon build --base-paths /src/src > /out/colcon_build.log 2>&1; then
  tail -40 /out/colcon_build.log
  exit 3
fi
case "${SIM_WORLD:-test_room}" in
  test_room) WRAP=/src/deploy/run_coverage_regression.sh ;;
  living_room) WRAP=/src/deploy/run_coverage_livingroom.sh ;;
  *) echo "unknown SIM_WORLD=$SIM_WORLD" >&2; exit 3 ;;
esac
code=2
for attempt in 1 2; do
  rm -rf /tmp/coverage_runs.*
  # shellcheck disable=SC2086
  LOG=/out/launch.log bash "$WRAP" "executor:=${EXECUTOR:-nav2}" ${EXTRA_ARGS:-} \
    > /out/run.out 2>&1
  code=$?
  cp -f /tmp/coverage_runs.*/run1.json /out/report.json 2>/dev/null
  echo "attempt $attempt: exit $code"
  [ "$code" != 2 ] && break
  mv -f /out/run.out "/out/run_attempt$attempt.out" 2>/dev/null
done
grep 'COVERAGE_SUMMARY' /out/run.out 2>/dev/null | tail -1
exit "$code"
