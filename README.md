<div align="center">

# OOMWOO ROS 2 Tools

*Open-source robot vacuum you build yourself.*

Cleaning · Docking · Localization · ROS 2 Jazzy · Nav2 · Gazebo

![License](https://img.shields.io/badge/license-Apache--2.0-blue)
![Status](https://img.shields.io/badge/status-active-brightgreen)
[![Part of OOMWOO](https://img.shields.io/badge/part%20of-OOMWOO-5eead4)](https://github.com/makerspet/oomwoo)

</div>

Reference ROS 2 packages for the [OOMWOO](https://github.com/makerspet/oomwoo)
open-source robot vacuum — **one home for the vacuum's ROS 2 packages** instead of a
repo per package. Behaviours like partition-and-clean, localization, docking and
map-and-clean live here so they build, test and version together.

## Packages

- **`oomwoo_coverage`** — boustrophedon cell-decomposition coverage cleaning: drives a
  full-room sweep through Nav2 (or the reactive executor, `executor:=reactive`), with
  gap-fill and wedge recovery. `coverage_estimator` keeps track of the cleaned floor
  from the robot's localized pose.
- **`oomwoo_nav_localize`** — kidnapped-robot relocalization (global correlative
  scan-match + AMCL) so the robot can recover its pose from any start position on a
  known map.
- **`oomwoo_sim_support`** — everything needed to run *and measure* the above headless
  in Gazebo: sim bring-up, a ground-truth pose publisher, the coverage meter, the
  kidnap injector, and the CLI regression runners.
- **`oomwoo_dock`** — finding the charging dock with the LiDAR, reversing into it
  (`dock.launch.py`), and the whole cycle around it: out of the dock, clean, home to
  charge, back to the job (`dock_cycle`); see
  [Cleaning from the dock](#cleaning-from-the-dock).
- **`oomwoo_clean`** — cleaning-specific navigation, the home for the
  from-scratch cleaning-with-map rebuild. Ships the drive-to-goal behavior
  (`cleaning.launch.py`) and a nav-with-map launch (`nav.launch.py`); see
  [Cleaning with a map](#cleaning-with-a-map) below.
- **`oomwoo_clean_ui`** — RViz debug tooling for cleaning
  (`cleaning_debug.launch.py`): a ready-made layout with the coverage plan,
  robot, LiDAR, map and covered grid pre-added. Split out so its `rviz2`
  dependency stays off the robot runtime.

## Tutorials

Step-by-step guides on makerspet.com:

- [Simulate OOMWOO-One in Gazebo with ROS 2](https://makerspet.com/blog/simulate-oomwoo-one-robot-vacuum-in-gazebo-with-ros-2/) — bring up the simulation from scratch.
- [Write your first OOMWOO ROS 2 package](https://makerspet.com/blog/write-your-first-oomwoo-ros-2-package/) — a hello-world package in the dev image.
- [Headless sim & coverage cleaning (for LLM agents)](https://makerspet.com/blog/oomwoo-headless-sim-coverage-cleaning-llm-agents/) — run and measure cleaning with no display.
- [The phantom obstacle: teaching OOMWOO to clean near walls](https://makerspet.com/blog/oomwoo-phantom-obstacle-cleaning-fix/) — how the "wedges near furniture" bug was root-caused and fixed.

## Essential commands

Run inside the `makerspet/oomwoo:jazzy-dev` container (each launch in its own
terminal). The default robot model is `oomwoo_one`.

```bash
# select the robot description
kaia config robot.model oomwoo_one

# start the Gazebo simulation
ros2 launch oomwoo_gazebo world.launch.py

# build a map with SLAM while you drive
ros2 launch oomwoo_bringup navigation.launch.py use_sim_time:=true slam:=True

# open RViz to watch the robot and map
ros2 launch oomwoo_bringup monitor_robot.launch.py use_sim_time:=true

# drive with the keyboard
ros2 run kaiaai_teleop teleop_keyboard

# watch the bumpers (contact-tolerant cleaning relies on these)
ros2 topic echo /bumper_left/contact
ros2 topic echo /bumper_right/contact

# save the map you built
ros2 run nav2_map_server map_saver_cli -f ~/maps/map
```

## Cleaning with a map

Drive-to-goal cleaning on a loaded map: drop a goal in RViz, watch the robot
navigate there with Nav2, and (in sim) watch the floor marked clean wherever it
goes. It is split into composable commands — one per terminal — so you see each
one's logs live, and can swap any layer independently (a physical robot for the
sim, or another behavior for cleaning).

```bash
# 1. robot source — Gazebo sim (GUI on, living_room by default).
#    Swap for a real robot: ros2 launch oomwoo_bringup physical.launch.py
ros2 launch oomwoo_gazebo world.launch.py

# 2. navigation on the existing map (AMCL + Nav2). coverage:=true adds the
#    sim-only ground-truth coverage meter (off by default).
ros2 launch oomwoo_clean nav.launch.py use_sim_time:=true coverage:=true

# 3. cleaning behavior — bridges RViz 2D Goal Pose to Nav2 and marks coverage.
#    Swap for another behavior later (docking, ...).
ros2 launch oomwoo_clean cleaning.launch.py

# viewer — RViz with the covered grid and the goal/pose tools
ros2 launch oomwoo_clean_ui cleaning_debug.launch.py
```

In RViz, drop a **2D Goal Pose** — the robot drives there and the covered grid
fills in along its path. In sim the robot **localizes itself** at the spawn pose
(`nav.launch.py` seeds AMCL, `auto_localize:=true` by default), so no manual 2D
Pose Estimate is needed; keep the sim spawn pose and `nav.launch.py`'s
`x_pose`/`y_pose` in sync so it lands in the right place.

The nav and cleaning commands are robot-agnostic; only command 1 changes between
sim and a real robot. On a real robot, pass `auto_localize:=false` (its pose is
unknown — seed it with RViz's **2D Pose Estimate**) and `coverage_estimate:=true`
instead of `coverage:=true`. The latter needs the sim's ground truth; the
estimate comes from the robot's own localized pose (`coverage_estimator`), so
it works on both. In sim you can turn on both and compare them in RViz.

**Debugging with perfect localization.** The sim's odometry is noise-free, so
you can take AMCL (and any map/scan mismatch) out of the picture entirely:

```bash
ros2 launch oomwoo_clean nav.launch.py use_sim_time:=true localization:=truth
```

`localization:=truth` (sim only) skips AMCL and publishes a static identity
`map→odom`, so `map→base` tracks the true pose exactly — useful for isolating
navigation, map, or tuning issues from localization error.

## Quickstart — reproduce the regressions

Copy-paste. Needs Docker on a native **x86-64 Linux** box (not ARM / not an
M-series Mac, and not Docker Desktop on Windows — see the note at the bottom).
Nothing else to install: these packages ship **prebuilt** in the dev image.

### 1. Get the dev image (~10 min, mostly the download)

```bash
# ROS 2 Jazzy + Nav2 + Gazebo + oomwoo_one + these packages, ~9.5 GB
docker pull makerspet/oomwoo:jazzy-dev

# spin it up and get a bash prompt inside (same flow as the makerspet tutorials)
docker run -it --name oom makerspet/oomwoo:jazzy-dev
```

Everything below runs at the **container's bash prompt**. The packages are
already built and sourced — nothing to clone. (Editing them? Rebuild with
`colcon build --symlink-install --packages-select oomwoo_coverage
oomwoo_nav_localize oomwoo_sim_support oomwoo_clean oomwoo_clean_ui` in
`/ros_ws`.)

### 2. Kidnapped-robot test (~4 min)

```bash
bash /ros_ws/src/oomwoo-ros2-tools/deploy/run_reloc_regression.sh
```

Teleports the robot to 10 random spots and recovers each. Prints per-trial lines
and a summary; exits 0 on pass. Expect:

```
RELOC_SUMMARY passed=10/10 success_rate=1.00 target=0.90 ... suite_pass=True
```

### 3. Coverage test (~20 min)

```bash
bash /ros_ws/src/oomwoo-ros2-tools/deploy/run_coverage_regression.sh
```

Sweeps the room, then a gap-fill pass. Prints `COVERAGE_REPORT` lines and a
summary; exits 0 on pass.

### 4. Coverage on the stock living_room (~20 min)

```bash
bash /ros_ws/src/oomwoo-ros2-tools/deploy/run_coverage_livingroom.sh
```

Same harness on the cluttered stock living_room. The room is tight, so efficiency
lands below the open test_room's by design. Note this suite is **variable**
(~50–85 % across runs) and may not meet the 90 % gate the runner enforces — a
known open item on this furniture-dense world (a hard under-furniture pocket
where the robot intermittently wedges), not a regression failure.

### Watching it with the Gazebo GUI

Every simulation runs identically with or without the GUI — one switch:

```bash
ros2 launch oomwoo_sim_support coverage_regression.launch.py gui:=true
```

(Headless is the default; `gui:=true` needs a display, e.g. `docker run` with
X11 forwarding as in the makerspet simulation tutorial.)

### Pausing, resuming and repeating a coverage job

```bash
ros2 service call /coverage_planner/pause  std_srvs/srv/Trigger   # stop, keep the place in the plan
ros2 service call /coverage_planner/resume std_srvs/srv/Trigger   # go on from there
ros2 service call /coverage_planner/cancel std_srvs/srv/Trigger   # end the job
ros2 service call /coverage_planner/start  std_srvs/srv/Trigger   # when it is over: the next one
ros2 topic echo /coverage_planner/status                          # JSON, latched
```

After a pause the job is `stopping` until Nav2 has confirmed that its goal is over.
Once it is `paused` anything else may drive the robot, for example to the dock: after
`resume` it goes back to the waypoint it was at. With the planner parameter
`autostart:=false` the first job waits for `start`, too.

A new job plans the whole floor again. Before it starts, the planner calls
`reset_coverage`, which whoever publishes `covered_grid` should offer (here
`/coverage_meter/reset`). Without that service the old coverage would be wrong, so the
planner ignores it, and the job cleans every row but fills no gaps.

| `state` | `reason_code` | |
|---|---|---|
| `waiting` | `WAITING_FOR_START` | with `autostart:=false` |
| `waiting` | `WAITING_FOR_MAP`, `WAITING_FOR_POSE`, `WAITING_FOR_NAV2` | what is still missing |
| `cleaning` | empty | |
| `recovering` | `BUMPER_OR_WEDGE` | backing away from something it has touched, or out of a tight spot |
| `stopping`, then `paused` | `PAUSE_REQUESTED` | |
| `stopping`, then `cancelled` | `CANCEL_REQUESTED` | |
| `stopping`, then `done` | `SWEEP_COMPLETE` | all rows and gap-fill passes are done |
| `stopping`, then `done` | `TARGET_REACHED` | with `stop_at_target:=true` |

Other programs may rely on these codes: there can be more of them later, but none is
renamed or gets another meaning.

### Cleaning from the dock

```bash
ros2 launch oomwoo_sim_support dock_cycle.launch.py        # the robot wakes up in its dock

ros2 service call /dock_cycle/start std_srvs/srv/Trigger   # clean, or go on with a paused job
ros2 service call /dock_cycle/pause std_srvs/srv/Trigger   # stop right here, keep the job
ros2 service call /dock_cycle/dock  std_srvs/srv/Trigger   # go home and stay there, keep the job
ros2 service call /dock_cycle/stop  std_srvs/srv/Trigger   # end the job, stay here
ros2 topic echo /dock_cycle/status                         # JSON, latched
```

`dock_cycle` hands the robot from the coverage planner to Nav2, from Nav2 to
`dock_drive`, and back, so that only one of them drives at a time. The robot goes home
when the job is done and when the battery is below 20 %. Once it has charged to 80 % it
goes back to a job that a low battery interrupted. A docking counts only when
`/battery_state` says that the battery is charging.

If it does not get home, it has its pose checked and tries twice more. After that it no
longer trusts the map and looks for the dock: `dock_search` drives around with nothing
but the LiDAR, the odometry and the bumpers, and turns the robot's tail to one wall
after the other, until the receivers see the dock's beacon. That also finds a dock that
somebody has moved.

When somebody carries the robot off in the middle of its work, `localization_health`
sees that the LiDAR no longer fits the map. The robot stops, `localization_manager` looks
for the new pose, and the job goes on. `dock_cycle` is also the behaviour behind its
fallback, `dock_search`: without a clear answer the robot looks for its dock in the same
way, and asks for the pose again as it drives. In the dock it knows where it is, charges,
and goes back to the job. To try that:

```bash
ros2 service call /kidnap_injector/kidnap std_srvs/srv/Trigger               # carry it off
ros2 launch oomwoo_sim_support dock_cycle.launch.py accept_confidence:=2.0   # no pose is clear enough
```

`/dock_cycle/status` is the state of the whole robot, in the format of
`/coverage_planner/status`. While the planner has the robot, or the robot stands on the
floor, it repeats the planner's status (see the table above). It adds:

| `state` | `reason_code` | |
|---|---|---|
| `returning`, `docking` | `LOW_BATTERY`, `JOB_DONE`, `DOCK_REQUESTED` | why it goes home |
| `returning`, `docking` | `DOCK_UNREACHABLE`, `DOCK_NOT_FOUND`, `NO_CHARGE` | the last try failed like this, the next one is running |
| `docked` | `CHARGING_TO_RESUME` | goes on by itself when there is enough in the battery |
| `docked` | empty | stays there |
| `undocking` | empty, or one of the codes above | drives straight out of the bay |
| `recovering` | `LOCALIZATION_LOST` | finds out where it is |
| `searching` | `LOCALIZATION_LOST`, `DOCK_UNREACHABLE`, `DOCK_NOT_FOUND` | looks for the dock without the map |
| `error` | `DOCK_NOT_FOUND`, `NO_CHARGE`, `DOCK_EXIT_BLOCKED` or `PLANNER_NOT_ANSWERING` | gave up; `start`, `dock` and `stop` still work |

In the simulation `battery_sim` publishes `/battery_state`. It charges only while the
robot really touches the contacts, and it runs 20 times as fast as a real battery
(`battery_speedup`), so the job needs a charge on the way. For another world give
`world`, `map`, the mouth of the dock in the map (`dock_x`, `dock_y`, `dock_yaw_deg`,
pointing into the bay) and the robot's pose in the dock (`x_pose`, `y_pose`, `yaw`).

The regression runs one whole cycle (~15 min). It passes if the robot charged on the way,
cleaned 90 % of the floor and ended in its dock:

```bash
bash /ros_ws/src/oomwoo-ros2-tools/deploy/run_dock_regression.sh
```

### Other vacuum models

The launches follow the kaiaai convention: `kaia config robot.model <package>`
selects the robot description, or pass it explicitly:

```bash
ros2 launch oomwoo_sim_support coverage_regression.launch.py robot_model:=proscenic_m6pro
```

The regression scripts pin `oomwoo_one` by default so results are reproducible.

### Repeat runs / variance

```bash
RUNS=3 bash /ros_ws/src/oomwoo-ros2-tools/deploy/run_coverage_regression.sh
```

Runs the suite 3× and prints min/max/mean/stdev for each metric. Exit codes:
`0` all pass, `1` a run missed its targets, `2` measurement invalid (the meter
detected ground-truth pose teleports — the sim is unstable on that host; or the
cleaning job never started or never moved, e.g. Nav2 did not come up or
bt_navigator never activated).

### Notes

- **Host requirement:** the results assume a real x86-64 Linux host (or CI
  runner). Docker Desktop on Windows runs inside a WSL2 VM and ARM Macs emulate
  x86 — both destabilize Gazebo physics (the ground-truth pose can teleport). The
  regression detects that and reports "sim unstable" (exit 2) instead of garbage.
- **Speed:** on 4 vCPU the sim runs ~real-time. On fewer cores it's slower but the
  metrics are unaffected (they're measured in sim time).
- **Reports:** JSON lands at `/root/coverage_report.json` and
  `/root/reloc_report.json`; live logs at `/tmp/coverage_regression.log.1` etc.
- **Clean up:** `exit` the container, then `docker rm -f oom` on the host.

Milestone design notes and the measured M1/M2 baselines are archived under
**[docs/etc/](docs/etc/)**.

## Credits

The initial packages here were authored by **[Jayadev Rana](https://github.com/jayadevrana)**,
commissioned for OOMWOO's M1/M2 milestones — coverage cleaning, kidnapped-robot
localization, a headless Gazebo regression harness, and a Raspberry Pi runtime
baseline. Per-file copyright headers are preserved. Originally developed at
[jayadevrana/oomwoo-m1-ros2](https://github.com/jayadevrana/oomwoo-m1-ros2). Thank you,
Jayadev.

## Contributing

New ROS 2 vacuum packages and improvements are welcome. See the OOMWOO
[requests for contributions](https://github.com/makerspet/oomwoo#-requests-for-contributions)
and [CONTRIBUTING](https://github.com/makerspet/oomwoo/blob/main/docs/CONTRIBUTING.md).
Say hi in the [discussions](https://github.com/makerspet/oomwoo/discussions) or on
[Discord](https://discord.gg/3y2JKz5T25).

## License

[Apache License 2.0](LICENSE).
