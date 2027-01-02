# Experimental feature exclusion

Filtering supports monocular, monocular-inertial and RGB-D tracking.
A frame filter produces a CV_8UC1 mask in the original input-image coordinates:
0 means eligible, 255 means excluded. Image pixels, calibration, source times
and IMU data are unchanged. Stereo mask propagation is not implemented.

`FrameFilter.h` is the provider interface. `NoFilter`, `CachedMaskFilter` and
`YoloSegmentationFilter` implement it. `FrameContext` binds source image identity
and timestamp to the image. `FilterResult` carries the exclusion mask and an
optional `InstanceSegmentation` (see [Instance labels](#instance-labels)). The native YOLO provider uses ONNX Runtime CPU,
with no Python interpreter or subprocess at inference time.
The core `FeatureMask.h` helper depends only on OpenCV, not a network runtime.

The existing `System::TrackMonocular(image, time, imu, filename)` API remains
available. An overload additionally takes `exclusionMask`, `rejectMasked=true`,
and an optional `FeatureFilterStats*`. Both initialization and normal monocular
Frame construction classify extracted keypoints before frame arrays/grids are
built. Rejected keypoints and their descriptor rows are compacted together.
The diagnostics retain original candidate indices, keypoints and eligibility;
these are distinct from geometric outliers and do not delete existing map points.
With `rejectMasked=false`, diagnostics are produced while every feature remains.
Empty masks bypass filtering; zero-valued masks preserve extractor outputs.
Fully excluded images provide no visual features and may cause tracking loss.

`TrackRGBD` has the corresponding overload. Its mask uses registered color
image coordinates. Rejection happens before depth lookup, so each retained
keypoint keeps its own descriptor, depth and virtual stereo coordinate.

This variant rejects by keypoint centre after normal ORB feature-budget
allocation, without refilling the background budget. Descriptor-patch overlap
is not independently tested. Dilation is an explicit pixel-space policy.

## Moving objects of any kind (RGB-D)

`DepthMotionCheck` finds moving objects without a network, by comparing each depth image with earlier views. It runs inside the tracker and adds its marks to the exclusion mask. Switch it on in the settings file:

```yaml
RGBD.MotionCheck: 1
```

Use it together with person masks. Alone it misses people who are in view from the first image. Results and limits are in section 2.10 of `project/docs/UPSTREAM_FIXES_AND_ADDITIONS.md`.

Related options after a loss of tracking, all off by default: `RGBD.RestartSeconds` (start a new map after this time of usable images that do not match), `RGBD.MinStartFeatures` (default 500) and `RGBD.LinkNewMap` (start the new map at the last known pose).

## Native build and model

The optional provider uses the [ONNX Runtime C++ API](https://onnxruntime.ai/docs/get-started/with-cpp.html).
The local SDK is `../third_party/onnxruntime-linux-x64-1.23.2` (outside Git).
For another checkout, download/extract the Linux x64 SDK from the
[official 1.23.2 release](https://github.com/microsoft/onnxruntime/releases/tag/v1.23.2)
into a local directory; no system-wide installation is needed.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DORB_ENABLE_ONNX_FILTER=ON \
  -DONNXRUNTIME_ROOT="$PWD/../third_party/onnxruntime-linux-x64-1.23.2"
cmake --build build --target generate_semantic_masks orbslam_dataset_player live_runner -j2
```

`ORB_ENABLE_ONNX_FILTER` defaults OFF. Baseline and cached builds then need
only the existing OpenCV/OpenSSL dependencies. Requesting native inference in
such a build produces an explicit error.

The local model is `../model_assets/segmentation/yolo11n-seg.onnx`.
Accepted exports are static FP32 batch-1 YOLOv8/YOLO11 segmentation models with
raw `[1,4+classes+mask_channels,anchors]` and `[1,mask_channels,H,W]` outputs,
plus Ultralytics `task=segment` metadata. Incompatible/dynamic/end-to-end/NMS
exports are rejected. This is not an arbitrary ONNX model runner.

Python is needed only for one-time export from `.pt` (or for the optional
Python generator). The existing `person-seg-env` now contains ONNX 1.19.1.
If needed: `../person-seg-env/bin/python -m pip install onnx==1.19.1`.
Export using the existing weights:

```bash
YOLO_AUTOINSTALL=false ../person-seg-env/bin/python - <<'PY'
from ultralytics import YOLO
YOLO('../model_assets/segmentation/yolo11n-seg.pt').export(
    format='onnx', imgsz=640, batch=1, dynamic=False, half=False,
    nms=False, simplify=False, opset=17, device='cpu')
PY
```

The native provider performs centered letterbox resize/padding (114), RGB
NCHW normalization, best-class selection, class-aware NMS, prototype-mask
reconstruction and padding removal. It upsamples logits before thresholding
and cropping to original-image boxes, matching `retina_masks=True`. It unions
selected instances and dilates in original pixels. Defaults: class 0, confidence
0.20, IoU 0.70, dilation radius 2, maximum 300 detections, two CPU threads.
Every frame is processed synchronously; there is no stale-mask reuse or frame
skipping. See [Measured throughput](#measured-throughput) for camera-cadence
timing on the development machine.

A 320x320 export (`yolo11n-seg-320.onnx`) uses the same command with
`imgsz=320`. The provider reads the input size from the model, so no other
option changes.

### Measured throughput

Measured on 2026-12-06 on the WSL development machine (CPU only, ONNX Runtime
1.23.2, 2 inference threads), replaying TUM `freiburg3_walking_xyz` RGB-D with
`--realtime` (827 frames, median source period 32.2 ms, about 31 Hz). Class 0,
confidence 0.20, IoU 0.70, dilation 2. Results are under
`../experiment_results/realtime_check_20261206/`.

| Run | Model input | Mode | Segmentation ms (median / p95 / max) | Frame processing ms (median / p95) | Frames over source period |
|---|---|---|---|---|---|
| `C_sync_frame_640` | 640x640 | synchronous, every frame | 92.5 / 112.1 / 145.8 | 112.2 / 132.3 | 826 / 826 |
| `B_sync_frame_320` | 320x320 | synchronous, every frame | 20.7 / 26.8 / 42.9 | 38.7 / 49.5 | 693 / 826 |
| `A_async_kf_320` | 320x320 | async, keyframes only | 19.2 median, 31.7 max | 14.2 / 18.1 | 0 / 826 |

Synchronous rows report segmentation as `filter_ms`; the async row reports
`inference_ms` from `semantic_keyframes.csv`. Frame processing is `track_ms`
and includes synchronous segmentation.

- At 640x640, inference alone takes about three source periods, so it cannot
  run on every frame at camera rate.
- At 320x320, inference alone fits within one source period (p95 26.8 ms
  against 32.2 ms), so a per-frame segmentation worker can keep up.
  Run in series with tracking, the combined cost (about 39 ms) still exceeds
  the period. Per-frame 320 segmentation therefore needs to run on its own
  thread, in parallel with tracking.
- The async keyframe run kept tracking within the period on every frame.
  Results were applied a median of 1 frame (38.8 ms) after their keyframe,
  2 frames at most.

These timings come from replay of one sequence on one machine. Live camera
input with concurrent acquisition has not been timed.

### Instance labels

The native provider also returns per-instance labels from the same decode
pass, in `FilterResult::instances` (`InstanceSegmentation.h`):

- `labels` is a `CV_32SC1` image in original-image coordinates. Pixel value
  `k` refers directly to `instances[k]`. Label 0 is background, and
  `instances[0]` is an invalid placeholder for it, so labels index the vector
  without an offset.
- Each `Instance` records the model class ID, detection score and cropped
  detection box in original-image pixels.
- Where kept masks overlap, a pixel belongs to the higher-scoring instance.
  A lower-scoring detection whose mask lies entirely under higher-scoring
  instances receives no label and no entry.
- Labels are not dilated. The exclusion mask remains the dilated union of
  all kept masks, unchanged from before instance labels were added.
- Instance IDs are local to one image. The same ID in two images does not
  imply the same object; identity across frames is left to object association.

A default-constructed `InstanceSegmentation` (`available()` is false) means
the provider did not segment instances: `NoFilter` and `CachedMaskFilter`
return it, and the mask cache stores only exclusion masks. A provider that ran
but detected nothing returns an all-zero label image with only the placeholder.

Synchronous rejection and point beliefs still use only the exclusion mask.
Asynchronous semantics also samples instance labels at each frame's keypoints
and passes them on as object observations (see
[Object observations](#object-observations)).

## Native standalone generation

```bash
project/apps/generate_semantic_masks ../datasets/acc_check_2_vi_ready \
  --output ../datasets/acc_check_2_person_masks \
  --semantic-model ../model_assets/segmentation/yolo11n-seg.onnx \
  --filter-classes 0 --filter-confidence 0.20 --filter-dilate 2
```

This executable links the same provider used by replay and live input, and
does not load ORB-SLAM3 or its vocabulary. It accepts a converted dataset with
`camera.csv` or a directory of PNG images and writes the cache format below.
Ctrl+C leaves an incomplete cache without `filter.json`. Existing output
directories are never overwritten. No Python packages are needed to run it.

## Optional Python standalone generation

The generator requires `ultralytics`, `opencv-python` and `numpy`. The existing
`../person-seg-env` has these installed (validated with Ultralytics 8.4.142).
For a separate environment: `python3 -m venv ../mask-env`, then
`../mask-env/bin/python -m pip install ultralytics==8.4.142 opencv-python numpy`.
Supply an existing segmentation `.pt` file via `--model` if the default local
weights are absent. No Python packages are needed for native cached replay.

From the repository root (use the existing segmentation venv):

```bash
../person-seg-env/bin/python project/tools/generate_semantic_masks.py \
  ../datasets/acc_check_2_vi_ready --output ../datasets/acc_check_2_person_masks \
  --classes 0 --confidence 0.20 --dilate 2 --device cpu
```

A converted dataset with `camera.csv`, or a TUM `rgb/` directory, is accepted.
Every input frame is processed, including frames with no detected people.
Outputs mirror image-relative paths with `.mask.png` appended. `index.csv`
contains the image key, source timestamp when available, dimensions and SHA256
of decoded BGR pixels. `filter.json`, written only on success, records the
model hash and policy configuration. Missing/stale/mismatched masks are errors;
an all-zero PNG explicitly records successful inference with no exclusions.
Existing output directories are refused. Local weights are required; the CLI
does not request an implicit model download. COCO class 0 denotes person,
including stationary people; this is semantic rejection, not motion detection.

`filtering.semantic.exclusion_mask` supplies the shared Python mask operation;
the standalone tool supplies model inference and source enumeration. Generating
masks does not require a SLAM run or feature CSV. Input padding is removed by
`retina_masks`; mismatched returned mask dimensions are rejected.

## Replay

```bash
../imu_test/.venv-irtsp/bin/python project/tools/run_irtsp_replay.py \
  ../datasets/acc_check_2_vi_ready --output ../experiment_results/person_reject \
  --mask-cache ../datasets/acc_check_2_person_masks --viewer
```

Add `--observe-masks` for diagnostics without rejection. Omit provider options for
the baseline. Both mono and mono-IMU use the same gate. `filtering.csv` records
per-frame detected, excluded and retained counts plus `filter_ms`. The native
`filter_config.json` records provider settings. `tracking.csv` track time
includes filtering; `filter_ms` separates its cost. Cached runs isolate mask effects from inference latency;
they do not demonstrate real-time segmentation performance.

For direct native inference during replay, replace `--mask-cache DIR` with:

```bash
--semantic-model ../model_assets/segmentation/yolo11n-seg.onnx --filter-threads 2
```

The Python wrapper only launches C++; it does not run the model. Both providers
support `--observe-masks`. `--mask-cache` and `--semantic-model` are mutually
exclusive. `--filter-*` parameters apply only to native inference. Add
`--sensor mono` for a visual-only control.

The native live consumer supports injection through
`OrbSlamRunner::setFrameFilter(provider, observeOnly)` before processing frames.
Its image keys are `live/<input counter>`; timestamps come from `LiveFrame`.
`live_runner --slam ... --semantic-model MODEL.onnx` exposes the same provider
and policy flags. Acquisition and recorded pixels remain untouched. Recorded
mask caches should not be attached to a fresh live session with different IDs.
Physical live input has not been tested for this change.

## TUM RGB-D replay with online inference

Create a view of a downloaded TUM sequence without copying image data:

```bash
python3 project/tools/prepare_tum_rgbd.py \
  ../datasets/rgbd_dataset_freiburg3_walking_xyz \
  --output ../datasets/freiburg3_walking_xyz_rgbd_ready
```

The helper uses closest-first, one-to-one RGB/depth association with a strict
20 ms tolerance, matching the TUM association procedure. Both source timestamps
are preserved in `camera.csv`; no images are resampled. The optional named
`depth_filename` column extends the native dataset format without changing
existing camera-only/iRTSP CSVs. The generated view depends on the raw dataset
remaining at its current path.

Run from a separate results directory so working-directory feature logs stay
outside the source checkout. Replace the output path for each new run:

```bash
repo=/home/joe/slam/ORB_SLAM3
run=/home/joe/slam/experiment_results/tum_walking_xyz_person_native
mkdir -p "$run"
cd "$run"
"$repo/project/apps/orbslam_dataset_player" \
  "$repo/Vocabulary/ORBvoc.txt" "$repo/Examples/RGB-D/TUM3.yaml" \
  /home/joe/slam/datasets/freiburg3_walking_xyz_rgbd_ready \
  --sensor rgbd --absolute-timestamps --no-viewer --output-dir "$run" \
  --semantic-model /home/joe/slam/model_assets/segmentation/yolo11n-seg.onnx
```

Omit `--no-viewer` for Pangolin. The mask is inferred for every replayed frame,
not loaded from a cache. CPU inference can make playback slower than the source
cadence, without dropping frames. `--absolute-timestamps` preserves TUM epoch
times in exported trajectories for comparison with the original ground truth.
Calibration/depth scale come from the existing TUM3 settings. Omit provider
flags for an RGB-D baseline; use `--observe-masks` for classification only.
The iRTSP replay wrapper remains specific to iRTSP; use the native player for TUM.

Tests: `python -m unittest discover -s project/tests -p test_semantic_masks.py`
using `person-seg-env`; build/run `test_feature_mask` for native extraction and
keypoint/descriptor correspondence checks.

Native tests:

```bash
cmake --build build --target test_feature_mask test_yolo_postprocess test_rgbd_feature_mask -j2
./build/test_feature_mask
./build/test_yolo_postprocess
./build/test_rgbd_feature_mask
```

Validation included pixel-exact comparison with Ultralytics 8.4.142 using the
same ONNX model and fixed square input on four images: portrait people, odd-size
people, a room frame and an empty image. This checks implementation agreement,
not segmentation accuracy or SLAM improvement. The square input differs from
the Python `.pt` predictor's default rectangular optimization; use
`rect=False, imgsz=640, retina_masks=True` for a like-for-like reference.

## Bonn RGB-D Dynamic replay

The [Bonn RGB-D Dynamic Dataset](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/)
uses the TUM file layout, so the same preparation tool applies. Every archive
checked lists 2–6 depth images in `depth.txt` that it does not contain, so
pass `--skip-missing-images`:

```bash
python3 project/tools/prepare_tum_rgbd.py \
  ../datasets/bonn/rgbd_bonn_person_tracking \
  --output ../datasets/bonn_ready/person_tracking --skip-missing-images
```

`project/config/Bonn_RGBD.yaml` holds the published RGB calibration. The
depth factor 5000 was inferred from depth values because the dataset page
does not state it. `Stereo.b` and `Stereo.ThDepth` are TUM3's, so the
close/far threshold matches the TUM runs.

`project/analysis/benchmarks/run_bonn_semantic.sh` runs the unfiltered,
synchronous and asynchronous configurations, and evaluates ATE with
`evo_ape --align --t_max_diff 0.02`.
`summarise_bonn_semantic.py` tabulates the repeated runs.

Ground-truth notes, checked on `person_tracking`:

- **Association window.** Ground truth is about 30 Hz, and its timestamps
  are 8–25 ms from the image timestamps. evo's default 10 ms window kept
  352 of 580 poses; 20 ms keeps 579.
- **Body frame.** `groundtruth.txt` gives the motion-capture marker body,
  not the camera. Relative rotations fit a fixed body rotation of about
  172°. It matches, row for row, the `T_ROS·T_m` that the dataset page gives
  for its reconstruction evaluation.
  - This does not change ATE or RPE magnitudes.
  - Anything that uses ground-truth orientation directly must apply it,
    for example projecting ground truth into images.
- **Lever arm.** The published 1.9 cm marker-to-camera offset changed
  filtered ATE by at most 1.3 mm. Ground truth is therefore used unchanged,
  as in published Bonn results.

## Asynchronous semantics

Pass `--async-semantics --semantic-model MODEL.onnx` to `live_runner`,
`orbslam_dataset_player`, or `run_irtsp_replay.py`. Live SLAM supports mono and
mono-IMU. Native replay also supports RGB-D. This mode requires the native
model and is mutually exclusive with `--observe-masks`. Use the same ONNX
model and postprocessing settings in the synchronous comparison, omitting
`--async-semantics`. Use `--realtime` when evaluating replay at camera cadence.

Tracking submits every frame to one inference worker before tracking it, so
inference of a frame runs in parallel with its own tracking. Each frame's
mask and instance labels are sampled at its distorted feature coordinates,
using the same nearest-neighbor resize as synchronous masks. Tracking drains
finished results at the start of each later frame, normally the next one.

The worker processes frames in submission order. At most three frames wait
behind the one in inference. When a fourth arrives, the oldest waiting frame
that has not become a keyframe is dropped. If all waiting frames are
keyframes, the oldest is dropped anyway, so latency stays bounded. A
monocular initialization reference frame is protected in the same way.
Reset or map changes discard work associated with the previous map.

Keyframe semantics come from the same results. A keyframe is built from one
frame (`KeyFrame::mnFrameId`) and shares its keypoints, so that frame's
sampled mask applies to the keyframe directly. This happens even while the
keyframe still waits in LocalMapping's queue. Each keyframe keeps the sampled
labels, so points triangulated from it later also get its vote.

This replaces the earlier keyframe-only queue (one in-flight keyframe, newest
pending keyframe, newest completed result), which discarded some finished
keyframe results. Runs before this change, such as `async_semantics_20261120`
and `realtime_check_20261206/A_async_kf_320`, used that queue; commit 543e72c
reproduces them.

Each visible point starts with a neutral prior. A masked observation multiplies
its motion odds by 4 and a background observation multiplies them by 2/3.
After at least two distinct keyframes, a probability at or below 0.35
classifies the point as static. A probability at or above 0.8 with at least
two masked votes classifies it as dynamic. All other points remain unknown.
These are semantic priors for the configured classes, including stationary
instances. Failed inference gives no evidence. The belief is separate from
mask sampling and matching, allowing future geometric evidence to enter the
point-level fusion policy.

Tracking excludes dynamic points from association and prefers static support
in the reference, motion-model, and local-map paths. Unknowns are available
during bootstrap and when static support is sparse. Point evidence persists
across frames within the running Atlas, including point replacement. Atlas
save/load retains the existing format and loaded points start unknown. The
gate leaves point lifecycle and bundle adjustment under the existing mapper.

`semantic_frames.csv` has one row per submitted frame: status (`segmented`,
`dropped_overload`, `inference_failed`, `map_changed`, `shutdown`), the
keyframe built from it, inference time, age at delivery, delivery frame,
tracking state, and counts of instances, instance-labelled features and
labelled features with a map point match. Keyframe rows (`keyframe` >= 0)
give the keyframe-only subset of the same stream.

`semantic_keyframes.csv` keeps its columns. Its status is `applied`,
`invalid_keyframe`, `map_changed`, `shutdown`, or the frame status when the
source frame was dropped or failed. `semantic_tracking.csv` records local-map
matches by classification and skipped dynamic candidates. Use the existing
tracking CSV for state and frame-processing latency.

With the viewer enabled, green points are static, blue points are unknown,
and red points are dynamic. Current-frame features inherit their associated
map point's color. Features without an established map point are gray, and
orange crosses mark geometric outliers. Delayed masks apply in the source
keyframe's coordinates.

The panel beside the current frame shows the latest successful segmentation
overlaid on its source frame, with the frame ID and instance count. The
preview can update before its mask has been applied to the map.

### Object observations

`project/object/ObjectFrameObservation.h` defines the per-frame input for
object tracking. Each segmented frame is joined with a snapshot of its own
tracking result, taken when `Track()` returned for that frame:

- frame ID, timestamp, map ID, tracking state, pose `Tcw`, and the keyframe
  built from the frame, if any;
- the instance label image and instance table, in original image coordinates;
- per keypoint: distorted and undistorted position, RGB-D depth, sampled
  instance label, and the inlier map point match with its world position and
  semantic classification.

Pass an `ObjectObservationSink` to `System::SetObjectObservationSink` after
`EnableAsyncSemantics` and before the first frame. Observations arrive in
increasing frame order, one frame behind tracking when inference keeps up.
`consume()` runs on the tracking thread under the map-update lock, so a sink
should enqueue and return. Dropped or failed frames are not delivered.
Pose and point positions are not updated by later optimization.

Measured on 2026-12-06 with the same TUM `freiburg3_walking_xyz` RGB-D
replay and settings as in [Measured throughput](#measured-throughput), with
the 320x320 model (results under
`../experiment_results/per_frame_async_20261206/`):

| Run | Frames segmented | Keyframes applied | Frames with instances | Instance-labelled features | Frame processing ms (median / p95) |
|---|---|---|---|---|---|
| `A_async_kf_320` (keyframe-only queue) | keyframes only | 348 / 372 | n/a | n/a | 14.2 / 18.1 |
| `D_async_frame_320` (per frame) | 826 / 827 | 382 / 382 | 701 (329 of them keyframes) | 141,439 (73,823 on keyframes) | 18.1 / 25.1 |

- Every result was delivered one frame after its source frame. Inference took
  20.9 ms median and 34.4 ms max. Submission-to-delivery latency was 43.8 ms
  median and 82.1 ms max. No frame was dropped, and the one `shutdown` row
  is the final frame.
- Frame processing rose by about 4 ms median from sharing the CPU with
  inference, and stayed within the source period on every frame.
- Instance-labelled features with a map point match come almost entirely
  from keyframes (62,467 of 63,078). On ordinary frames, dynamic points are
  excluded from association, and new points are created only at keyframes.
  Object tracking on ordinary frames therefore relies on keypoints and
  depth more than on map point identities.
- ATE RMSE was 15.3 mm (per frame) against 17.0 mm (keyframe-only) in this
  single run each (`compare_A_vs_D/`). Multi-threaded runs vary between
  repetitions, so this difference is not established.
