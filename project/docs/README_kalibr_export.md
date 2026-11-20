# DatasetIO → Kalibr export

This adapter reads the committed DatasetIO camera stream and independent raw
`gyro.csv` / `accel.csv`. It never edits the source recording or recorder.
It requires Python 3.10+ and Pillow (already installed in the system Python).
Kalibr/ROS is needed only for optional bag creation or bag inspection.

## Commands

Run from `/home/joe/slam/ORB_SLAM3`:

```bash
python3 project/tools/kalibr_export.py \
  --source ~/slam/dataset/irtsp_validation_final_20261001 \
  --output ~/slam/calibration/kalibr/my_session \
  --imu required

python3 project/tools/validate_kalibr_export.py \
  ~/slam/calibration/kalibr/my_session

python3 project/tests/test_kalibr_export.py
```

`--imu auto` (default) includes IMU when both raw streams exist. `--imu omit`
exports camera-only data even if IMU is present. Missing one raw stream,
insufficient samples or unknown IMU units cause an error. Legacy combined
`imu.csv` is deliberately not treated as independent raw data; those recordings
can still be exported camera-only. Native camera-only datasets with only
`timestamp_ns,filename` are supported using their existing common-clock timestamps.

The output is:

```text
my_session/
  raw/
    cam0/<timestamp_ns>.png
    imu0.csv                 # omitted for camera-only export
  export_info.json
  my_session.bag             # optional
  bagcreater.log             # when invoked by the exporter
```

Existing output directories are refused. Image storage defaults to hard links,
falling back to copies if linking is unavailable. `--images hardlink`, `copy`,
or `symlink` selects an explicit method. No image is recompressed. Hard-linked
images share storage with the recording; treat both datasets as immutable.
Symlinks need the source tree to remain accessible and work for native bagcreater.
Docker export refuses symlink mode because the source targets lie outside its
single export-directory mount.

## Interpolation and validation

The output timeline is the original raw gyro `host_ts` sequence. Gyro values
are retained exactly. Accelerometer values are interpolated independently on
all three axes between the two source samples surrounding each gyro timestamp.
An exact accel timestamp uses its original value, including either boundary.
Unbracketed gyro samples are omitted and counted; no extrapolation occurs.
Nearest accel offsets are diagnostics only, never measurement pairing.

Interpolation uses original double seconds, before converting timestamps to
`round(host_ts * 1e9)` (Python nearest rounding with ties to even). The original
iPhone monotonic epoch is retained for both camera and IMU. PC arrival clocks,
wall clocks, affine clock fitting and separate stream rebasing are not used.
Duplicate or regressing source timestamps and nanosecond-rounding collisions
are rejected rather than silently sorted/repaired.

The maximum allowed interpolation span defaults to 1.5 times the measured
median accel interval (~15.07 ms for the validation recording). Any gyro bracket
exceeding it is reported and aborts export before writing files. The optional
`--max-accel-span-ms` overrides this explicit quality criterion.

Before export every PNG is fully decoded and checked against camera CSV geometry
and its associated intrinsics geometry/timestamp when those records are present.
Only source-referenced images are exported; orphans are not assigned timestamps.
All dimensions must remain consistent. Raw IMU units must be declared in session
metadata as rad/s and m/s². Measurements are not scaled, rotated or gravity-corrected.

The independent validator reads the raw export back, checks timestamp filenames,
checks every image's SHA-256 and dimensions, and independently recomputes every
accel bracket/value with a different equivalent interpolation expression. It
verifies gyro equality, counts, overlap, full IMU coverage of the camera interval,
and expected camera (~30 Hz) / raw IMU (~100 Hz) rates. This validator targets
our current acquisition configuration; other deliberate rate configurations
would require revisiting those explicit acceptance bounds.

`export_info.json` records counts, camera/IMU ranges, measured rates, dropped
boundary samples, interpolation spans/threshold, signed accel-minus-gyro phase
statistics, image storage method, timestamp conversion/rebasing, units, validation
and optional bag creation status. `complete` means the requested export steps
succeeded; it is not a calibration result. Failed bag creation preserves a
validated raw folder and logs its error.

## Optional bag creation

In a native ROS environment where `kalibr_bagcreater` is on PATH, append
`--make-bag`. `--bagcreater /path/to/wrapper` also supports environments which
require `rosrun kalibr kalibr_bagcreater`.

This WSL distro has no `/opt/ros` or working Linux Docker integration, but the
existing Windows Docker installation contains `kalibr:ros1-20.04`. The full
exporter command tested here is:

```bash
python3 project/tools/kalibr_export.py \
  --source ~/slam/dataset/irtsp_validation_final_20261001 \
  --output ~/slam/calibration/kalibr/my_session_with_bag \
  --imu required --make-bag --docker-image kalibr:ros1-20.04 \
  --docker-executable '/mnt/c/Program Files/Docker/Docker/resources/bin/docker.exe'
```

The container runner is specifically for the existing Noetic Kalibr image:
`/opt/ros/noetic/setup.bash`, `/catkin_ws/devel/setup.bash`, and
`rosrun kalibr kalibr_bagcreater`. Windows Docker uses the WSL distro's UNC
path from `WSL_DISTRO_NAME`; the exported hard links are ordinary readable PNGs
inside the container. No dependency/image installation is performed.

`inspect_kalibr_bag.py` runs in ROS1 Python with `--bag BAG --raw RAW` and an
optional `--report JSON`. It checks every topic timestamp against filenames/CSV,
every IMU value against the raw export, topic counts and image-message geometry.
Kalibr's upstream bagcreater converts RGB PNGs to `mono8` in the bag; the raw
export PNGs remain byte-for-byte unchanged.

## Empirical validation, 2026-10-01

Final full export:
`~/slam/calibration/kalibr/irtsp_validation_final_20261001_docker/`.
All 750 source images exported via hard links and validated at 1280 × 720.
Input gyro/accel counts: 2526 / 2526; output IMU: 2525; one leading gyro omitted.
Camera rate: 29.999409 Hz; gyro/accel rate: 99.556374 Hz; output: 99.556376 Hz.
Mean/max interpolation span: 10.044560 / 10.045625 ms.
Following accel minus gyro: mean 1.255577 ms, min/max 1.255000 / 1.256000 ms.
No interpolation-gap violations. Raw camera-only export was also validated at
`/tmp/irtsp_kalibr_camera_only`; numerical and format tests pass independently
of hardware.

The existing container successfully ran Kalibr bagcreater. Full message readback:

| Topic | Count | First timestamp (ns) | Last timestamp (ns) |
|---|---:|---:|---:|
| `/cam0/image_raw` | 750 | 281683810921119 | 281708778079269 |
| `/imu0` | 2525 | 281683462895667 | 281708815365417 |

All header and bag timestamps matched the exported source timeline exactly;
all IMU values matched the CSV exactly. The epoch was empirically accepted
without rebasing. `bag_validation.json` retains the complete report. The original
exploratory export also remains at the sibling directory without `_docker`.
Black images from the phone facing down validate the exporter, not calibration.
No calibration, intrinsics averaging, extrinsic estimation or SLAM changes occurred.

## Previous IMU noise results and next recordings

Prior tools/results under `~/slam/imu_test/` include:

- `allan_deviation/allan_from_csv.py`, `allan_from_csv_v2.py`, `allan_results.txt`.
- `allan_results0927.txt`, `allan_new_results.txt`, `allan_old_results.txt`,
  associated curves/plots and `imu_synced_*.csv`.
- `iphone_imu.yaml`, `kalibr_recalibration/iphone_imu.yaml`, earlier calibration
  YAMLs/reports, and `overnight_imu.sh`.

The retired SensorLog workflow recorded through `imu_sync_receiver.py`: UDP on
port 5555, `gyroRotation*`, `accelerometerAcceleration*` converted from g to SI,
and acceleration interpolated to gyro timestamps before saving `imu_synced`.
The older preparation script maps that phone time to the PC camera clock with
an affine fit; none of that clock mapping is reused here. `allan_results0927.txt`
explicitly identifies `imu_synced_20260927_010431.csv`; `allan_new_results.txt`
has the same 1,075,093-sample / three-hour count but does not itself name its input.
The older output identifies `imu_synced_20260914_011035.csv` separately.
`overnight_imu.sh` now defaults to the raw iRTSP receiver; the SensorLog-era
receiver and manual video synchronization utilities were removed in cleanup.

Those findings are useful historical comparisons, but equivalence to iRTSP RAW
is not established. App configuration, sensor APIs/filtering and accel resampling
can change the noise spectrum. The newer strict Allan report also marks bias
random walk unresolved, so existing YAML random-walk values are not defensible
measurements from that report. No old noise values are copied into this export.
Collect a fresh long stationary iRTSP RAW recording later and analyse its raw
gyro and accel independently before assuming equivalent noise parameters.

Next collect a well-lit, sharp AprilGrid camera dataset covering image corners,
distances and target tilts for intrinsics, using the same lens/resolution and
reproducible focus settings intended for SLAM. For camera/IMU calibration, fix
the target and move the phone to excite rotation and translation on all axes,
keeping the target visible and avoiding shocks. Measure the actual printed target
rather than blindly copying the old 6×6 grid YAML. The existing YAML is
`~/slam/imu_test/kalibr_recalibration/aprilgrid.yaml` (25.5 mm tags, spacing ratio
0.2941176471). Kalibr's [camera/IMU collection guidance](https://github.com/ethz-asl/kalibr/wiki/camera-imu-calibration)
and [IMU noise model guidance](https://github.com/ethz-asl/kalibr/wiki/IMU-Noise-Model)
provide the relevant acquisition and stationary-noise requirements.
