# Experimental iRTSP visual-inertial replay

From `/home/joe/slam/ORB_SLAM3`:

```bash
cmake --build build --target orbslam_dataset_player -j2
python3 Examples/DatasetIO/run_irtsp_replay.py \
  /home/joe/slam/dataset/irtsp_camera_imu_calibration_20261006 \
  --output /home/joe/slam/imu_test/irtsp_results/my_vio_run
```

The output directory must be new. Replay runs at source cadence with no viewer;
add `--viewer` for Pangolin or `--fast` for unthrottled playback. Results
can be compared against a camera-only control using `--sensor mono` and a new
output directory; this keeps the same images, camera model and feature settings.
Inertial initialization depends on the asynchronous local mapper, so realtime
is the default. Ctrl+C
stops replay and exports available trajectories. If the final map has no
keyframes, the player skips the unsafe upstream EuRoC exporter and exits 2;
the wrapper reports failure while retaining the complete observations. The
wrapper echoes SLAM output live in the terminal and saves the same output in
`run.log`; use `--quiet` for file-only player output. Carriage-return frame
progress, stdout/stderr and final shutdown messages are retained. The wrapper
also saves `tracking.csv`,
`adapted_imu.csv`, trajectories, validation results, the exact settings, source
metadata, command, git revision, diff and adapter sources. Tracking state values
are ORB-SLAM3's enum: 1 not initialized, 2 OK, 3 recently lost, 4 lost.
An OK visual tracking state alone does not establish inertial initialization;
inspect the existing inertial initialization/optimization diagnostics in run.log.

Historical trajectory references are resolved through culled-keyframe parents
with null checks. A missing ancestor or a reference detached by reset cannot
anchor a trajectory pose. IMU updates mark these historical entries lost and
report `[TRAJECTORY REF]`; trajectory exporters omit them. Valid reference
chains retain their existing parent transforms. This addresses a native crash
in `Tracking::UpdateFrameIMU` during IMU reinitialization after tracking loss;
it does not change live tracking thresholds, calibration or IMU noise settings.
Keyframe culling can detach children of a keyframe that has no parent;
`ChangeParent(nullptr)` now handles that root case without dereferencing null.
The focused native regression uses real keyframe chains:

```bash
cmake --build build --target test_trajectory_reference -j2
./build/test_trajectory_reference
```

The verbose per-keyframe `[IMU INIT DBG]` trace is disabled by default in the
SLAM library. Add `--imu-init-debug` to this wrapper when investigating
initialization; the selected state is recorded in `run_info.json`. Direct
player/live-runner invocations can enable the same trace with
`ORB_SLAM3_IMU_INIT_DEBUG=1`. The wrapper also honors this environment variable.
Reset warnings (`[IMU INIT RESET]`), VIBA stage messages and other diagnostics
remain visible. This controls message generation, so the disabled trace does
not fill either the terminal or `run.log`.

`[IMU PRED DBG]` is also disabled by default. Add `--imu-pred-debug` to enable
its detailed prediction trace, or set `ORB_SLAM3_IMU_PRED_DEBUG=1` when invoking
the player/live runner directly. The wrapper honors the environment variable
and records `imu_pred_debug` in `run_info.json`. This controls only diagnostic
calculation/printing; IMU state prediction and its existing checks are unchanged.

On normal completion or Ctrl+C, replay also uses the live runner's existing
`SavePointCloudPLY` exporter to write `ORB_SLAM3_PointCloud_map_<id>.ply` in the
run output directory. Export is enabled automatically for monocular and
visual-inertial replay. These are ASCII PLY files containing sparse XYZ map
points, with bad/non-finite points excluded; they can be opened in CloudCompare
or MeshLab. Each nonempty valid Atlas map gets its own file in that map's
coordinate frame. Empty maps produce a log message and no PLY. Retained maps
are exported even if the final current map has no keyframes and trajectory
export is skipped. Point clouds are written after SLAM shutdown, rather than
continuously during playback.

New replays also save a reusable binary Atlas as `atlas.osa` after normal
completion or Ctrl+C. Shutdown waits for mapping/loop-closing and the viewer
before serialization; tracking and optimization algorithms are unchanged.
Save-time observation cleanup iterates snapshots because removing observations
can erase map points from the live map set. This avoids invalidated iterators
in `Map::PreSave` and `MapPoint::PreSave` after loop closure or map merging.
Atlas save snapshots exclude maps consumed by merges and empty maps, and are
rebuilt on every save. Loaded map backup containers are cleared after reference
reconstruction. Older files can contain a consumed map's stale keyframe-only
snapshot: the loader identifies it by retained keyframe pointers entirely owned
by another saved map and reports `[ATLAS LOAD] Skips obsolete merged-map snapshot`.
It restores the owning map once, preserving its graph connections.
Unlike PLY, the Atlas retains keyframes, descriptors, observations and map state.
Use `--save-atlas NAME.osa` to choose another filename inside the new output
directory, or `--no-save-atlas` to disable this export. The actual settings,
Atlas filename, size and SHA256 are recorded in `run_info.json`.

To reuse it for another recording:

```bash
python3 Examples/DatasetIO/run_irtsp_replay.py /path/to/converted_pass2 \
  --load-atlas /path/to/pass1_results/atlas.osa \
  --output /path/to/new_pass2_results --viewer
```

Loading starts a new session/map with independent IMU initialization. Place
recognition can merge overlapping maps; this is multi-session mapping, not
localization against a frozen map. Recognition/merging is not guaranteed.
Use the same vocabulary and compatible camera/IMU settings and software build.
The original Atlas is read only; the second run saves its own Atlas. Persistence
keys in the source YAML are overridden only in the output's settings copy.
The upstream API expects relative paths without `.osa`; the wrapper handles
that conversion, including Atlas paths outside the output directory.

The C++ player's `--check-atlas` option loads an Atlas and exits without reading
frames or saving a map. It requires a settings file containing
`System.LoadAtlasFromFile` and no `System.SaveAtlasToFile`; the load key is a
stem relative to the working directory, without `.osa`. The check prints the
loaded map/keyframe/point counts and confirms that deserialization succeeded.
`--resave-atlas` similarly loads without processing frames, but requires distinct
`System.LoadAtlasFromFile` and `System.SaveAtlasToFile` stems. It writes a clean
snapshot using the current serialization fixes; use a new output filename.
For a native crash investigation, add `--gdb` to capture thread backtraces in
the usual log. This requires GDB, preserves source-cadence playback, and records
the debugger command in the run manifest.

No additional Python packages are needed to replay. Regenerating settings uses
NumPy and PyYAML (already installed in this environment):

```bash
python3 Examples/DatasetIO/prepare_irtsp_settings.py \
  /home/joe/slam/calibration/kalibr/irtsp_camera_imu_calibration_20261006/calibration_20261009/candidate \
  /tmp/new_irtsp_settings.yaml
```

The checked-in `Examples/Live/iRTSP_VIO_20261009.yaml` is a separate experimental
candidate; it does not replace the older SensorLog settings. `IMU.T_b_c1` is the
inverse of Kalibr's `T_cam_imu`. Continuous IMU noise parameters are copied without
extra frequency scaling; ORB-SLAM3 performs its own discretization. Gyro random
walk 1e-5 remains an engineering assumption because Allan analysis did not
identify a defensible gyro +1/2 region. The candidate fitted the October 6
AprilGrid recording, so replaying that recording is a functional test, not
independent accuracy validation.

The wrapper defaults to `--validation quick`: it checks timestamps, rate/gap
integrity, source-clock mapping evidence, per-frame intrinsics association and
every image's existence, PNG header/CRC and dimensions. It reads only 33 bytes
per PNG, rather than decompressing all images before SLAM starts. The player
decodes images as they are used. Use `--validation full` for the previous
complete PNG chunk-CRC and decompression audit before replay; that reads the
entire image dataset and adds startup time. Both modes save their scope and
results in `dataset_validation.json` and the run manifest; quick validation
does not claim a full pixel-data audit. The standalone validator still defaults
to full validation. ORB vocabulary loading still occurs after validation and
its progress is now visible in the terminal.
Every decoded image must also match the calibrated resolution. Acquisition must
start in the same landscape orientation with the same lens/capture configuration.
No image rotation, K transformation, resize, PC arrival clock substitution or
network latency correction is applied. A new session can still differ in focus;
fixed-K accuracy must be evaluated separately.

The adapter is selected explicitly. It refuses a legacy combined `imu.csv` to
avoid applying the Apple-specific acceleration convention to derived data.
It preserves both raw files, gyro signs/units, and the original host timebase.
Only the derived SLAM input receives these changes:

1. Shift camera timestamps by -0.003995705172434107 seconds, following Kalibr's
   `t_imu = t_camera + timeshift_cam_imu`. This is exposure/sensor registration,
   not transport-delay compensation.
2. Retain gyro measurement times inside the camera interval and insert shifted
   camera boundary times. Linearly evaluate each independent sensor on that
   union timeline. Gyro is unchanged at native gyro sample times; acceleration
   is interpolated from its own timestamps. Added boundary samples make the
   integration intervals explicit at the approximately 100 Hz source rate.
3. Convert native Apple raw acceleration to specific force by negating all three
   components once. Do not rotate gyro/accel axes or subtract gravity.
4. Reject extrapolation, incomplete coverage, non-finite values, regressions,
   duplicates or raw IMU gaps above 15 ms. Feed each derived sample once;
   ORB-SLAM3 retains the last boundary for its next preintegration interval.
5. Subtract one common timestamp origin when making the ORB calls. Original
   source timestamps are retained in the raw dataset and tracking logs.

`adapted_imu.csv` contains specific force and interpolated/inserted samples; it
must not be reused as a native raw recording or for Allan analysis. Its row rate
is not the physical IMU sampling frequency.

No upstream tracking, optimization or initialization algorithm is changed.
The existing live runner still uses the SensorLog source. This replay work does
not claim that a live iRTSP-to-ORB adapter has been implemented or tested.

## On-device recordings (`video.mov` + `imu.bin.lzfse`)

An untrimmed take exported from iRTSP contains `manifest.json`, `video.mov` and
`imu.bin.lzfse`. Convert it once, then use the same replay wrapper:

```bash
cd /home/joe/slam/ORB_SLAM3
# Only the existing project venv; do not install into system Python.
../imu_test/.venv-irtsp/bin/python -m pip install irtsp av numpy pyliblzfse
../imu_test/.venv-irtsp/bin/python Examples/DatasetIO/import_irtsp_recording.py \
  ../dataset/2026-10-20T19-51-21_16a57e \
  --output ../dataset/irtsp_offline_20261020_195121
python3 Examples/DatasetIO/run_irtsp_replay.py \
  ../dataset/irtsp_offline_20261020_195121 \
  --output ../imu_test/irtsp_results/offline_20261020_195121_viewer --viewer
```

Both output directories must be new. Conversion preserves the original take,
expands the decoded images into RGB PNGs, and writes independent native `gyro.csv`
and `accel.csv`. PNGs take substantially more space than the compressed movie.
Omit `--viewer` for a headless run. Use a new replay output directory for each run.

The importer uses the installed official `irtsp.wire.decode_record` decoder;
its accelerometer output is already SI. No sign conversion, IMU interpolation,
camera-to-IMU time shift, resize or image rotation occurs during import. The
existing C++ replay adapter applies its usual calibration and acceleration
convention once. Calibration compatibility still requires the same device,
lens, physical startup orientation, resolution and capture configuration;
matching dimensions alone cannot establish the same orientation or focus.

Source timestamps come from a unique per-frame intrinsics association:
`videoStartHost + movie PTS` locates the corresponding raw intrinsics record,
within half a movie time-base tick (also capped below a quarter frame period).
The exact record `host_ts` becomes the frame's source timestamp. This is necessary
because MOV integer timestamps can be rounded to 1/600 s; using those rounded
times directly would discard the sensor's precision. Frames are not paired by
row index or nominal FPS. Missing or ambiguous associations, reuse, geometry
mismatches, corrupt images and sensor timestamp failures are refused.

`camera.csv` retains movie PTS, timescale, mapping residual and offline import
decode time. Capture/network arrival times are unknown and remain blank. Offline
conversion cannot measure transport delay. `sidecar_records.csv` preserves every
64-byte record, including format/focus metadata. The original manifest is copied
and source SHA256 hashes, decoded/packet counts, discarded packets, unused
intrinsics and sequence issues are retained in `import_report.json`. Sequence
gaps outside the replay interval are reported separately; gaps inside it fail
import. The wrapper accepts this explicit provenance separately from live RTCP
mapping; imported footage is never labelled as RTCP timestamped.

The October 20 take contains 5,603 movie packets and intrinsics records, but its
last movie packet is marked discard by the container: both FFmpeg and PyAV
decode 5,602 frames. Import retains all intrinsics records and reports the unused
last record, without inventing a replacement image. The measured `fx` varies
from about 824.5 to 910.8 px during this take; the existing experimental settings
use a fixed `fx` of 861.1 px. A functional replay does not establish calibration
accuracy under that focus variation.

Importer checks (from `Examples/DatasetIO`):

```bash
/home/joe/slam/imu_test/.venv-irtsp/bin/python -m unittest test_import_irtsp_recording.py
```

Hardware-independent adapter checks:

```bash
g++ -std=c++14 -Wall -Wextra Examples/DatasetIO/test_irtsp_imu_adapter.cc \
  Examples/DatasetIO/IrtspImuAdapter.cc -o /tmp/test_irtsp_imu_adapter
/tmp/test_irtsp_imu_adapter
```
