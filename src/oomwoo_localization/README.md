`slam_toolbox` wishlist:

### Desirable
- compute, output scan match quality - e.g. to detect robot-lost downstream
- output absolute (not normalized) scan match (per-point) scores

### Importance TBD
- configurable beam noise model, including 1/d^2 noise for triangulation-based 2D LiDARs

### Low importance
- match scan, drop scan points that don't match map, rerun scan matching to avoid transient obstacles influencing pose
- a localization mode switch to turn off new static obstacle addition

## `scan_odometry`

The wheels of a vacuum slip whenever it pushes against something, and the encoders count that as way and as turns. `scan_odometry` compares each scan with one it kept from a moment ago and takes the slip back. It needs nothing but the odometry of the wheels and the LiDAR, and publishes `odom` and `odom` → `base_footprint` in place of the driver:

```bash
ros2 run oomwoo_localization scan_odometry --ros-args -r wheel_odom:=/odom_wheel
```

In the simulation it is `odom_source:=scan_odometry` of `sim_bringup.launch.py` and `coverage_regression.launch.py`. The default there, `ground_truth`, is an odometry that never slips, and `robot_wheels` is the bare encoders.

A LiDAR that turns needs a driver that fills `time_increment`: the robot moves while it is being scanned. Along a bare corridor longer than the LiDAR can see, a slip stays unnoticed.
