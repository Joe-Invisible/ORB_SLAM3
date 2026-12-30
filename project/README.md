# Project additions to ORB-SLAM3

Upstream SLAM sources remain in `src/` and `include/`, including the preserved
runtime/Atlas fixes. Project applications and utilities live here:

| Directory | Purpose |
|---|---|
| `apps/` | Native dataset player and live entry points; their binaries |
| `dataset/` | Dataset reader/recorder and iRTSP IMU adapter |
| `live/` | Native live interfaces and RTSP/SensorLog backends |
| `tools/` | Python import, acquisition, validation, replay and calibration tools; `irtsp_io/` package |
| [`filtering/`](filtering/README.md) | Optional monocular feature rejection and shared semantic mask contract |
| `tests/` | Python and native project tests |
| `config/` | iRTSP, SensorLog and older monocular configurations |
| `analysis/` | Benchmark scripts and person-feature analysis |
| `legacy/monocular_live/` | Earlier monocular RTSP runner, retained for compatibility |
| `docs/` | Acquisition, replay, calibration and research context documentation; [upstream bug fixes and project additions](docs/UPSTREAM_FIXES_AND_ADDITIONS.md) |

From the repository root:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target orbslam_dataset_player live_runner -j2

../imu_test/.venv-irtsp/bin/python project/tools/import_irtsp_recording.py \
  /path/to/offline_take /path/to/converted_take

../imu_test/.venv-irtsp/bin/python project/tools/run_irtsp_replay.py \
  /path/to/converted_take --output ../experiment_results/my_run --viewer
```

Replay defaults to visual-inertial mode; add `--sensor mono` for visual-only.
The default calibration is `config/iRTSP_VIO_20261009.yaml`. Replay still sets
its working directory to the chosen output directory and exports the existing
tracking logs, trajectories, PLY clouds and reusable Atlas.

Historical outputs moved to
`/home/joe/slam/experiment_results/orb_legacy_20261102/`; models moved to
`/home/joe/slam/model_assets/segmentation/`. This relocates files rather than
deleting them or reclaiming total disk space. New benchmark/native default
outputs use the sibling `experiment_results/` directory; `SLAM_RESULTS_ROOT`
overrides that default. The replay wrapper continues to require `--output`.
For direct native live launches, start in the desired external run directory
so working-directory feature traces are also kept outside the source tree.

The old `Examples/DatasetIO`, `Examples/Live`, `Examples/Monocular-Live`, `docs`,
person-analysis and root benchmark launch paths are compatibility symlinks.
They preserve existing callers, including scripts in `imu_test/`, which was
not modified. C++ source files and tests now use the canonical paths above;
the compatibility links preserve launch/import paths, not every old C++ path.
The local `results` and `live_results` symlinks lead to the historical archive.
Archive/model directories and binaries are not part of a fresh Git checkout.

Tests:

```bash
../imu_test/.venv-irtsp/bin/python -m unittest discover -s project/tests -p 'test_*.py'
cmake --build build --target test_trajectory_reference -j2
./build/test_trajectory_reference
g++ -std=c++14 -I project/dataset project/tests/test_irtsp_imu_adapter.cc \
  project/dataset/IrtspImuAdapter.cc -o /tmp/test_irtsp_imu_adapter
/tmp/test_irtsp_imu_adapter
```

Python calibration/export tests also require Pillow. If it is absent from
your chosen venv, install there with `python -m pip install Pillow`; no global
Python install is required. The layout cleanup used the already installed
system Pillow for these tests without changing a Python environment.

Before these moves, the complete working source/configuration was checkpointed
at commit `427a683`, tag `pre-cleanup-20261102`. This layout change does not alter
SLAM thresholds, IMU conversion, time synchronization or calibration numbers.
