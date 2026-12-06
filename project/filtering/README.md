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
skipping. CPU throughput is not assumed sufficient for live camera cadence.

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

Instance labels are produced but not yet consumed: synchronous rejection,
asynchronous keyframe semantics and point beliefs still use only the
exclusion mask.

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

## Asynchronous keyframe semantics

Pass `--async-semantics --semantic-model MODEL.onnx` to `live_runner`,
`orbslam_dataset_player`, or `run_irtsp_replay.py`. Live SLAM supports mono and
mono-IMU. Native replay also supports RGB-D. This mode requires the native
model and is mutually exclusive with `--observe-masks`. Use the same ONNX
model and postprocessing settings in the synchronous comparison, omitting
`--async-semantics`. Use `--realtime` when evaluating replay at camera cadence.

Tracking submits keyframes to one inference worker. The queue keeps one
in-flight job, one newest pending job, and one newest completed result.
Completed masks are sampled at the source keyframe's distorted feature
coordinates, using the same nearest-neighbor resize as synchronous masks.
Results have no age cutoff. Reset or map changes invalidate work associated
with the previous map. Each accepted keyframe retains the sampled labels so
points triangulated later can use that observation.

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

`semantic_keyframes.csv` records queue drops, applied and invalid results,
inference time, application age, and point updates. `semantic_tracking.csv`
records local-map matches by classification and skipped dynamic candidates.
Use the existing tracking CSV for state and frame-processing latency.

With the viewer enabled, green points are static, blue points are unknown,
and red points are dynamic. Current-frame features inherit their associated
map point's color. Features without an established map point are gray, and
orange crosses mark geometric outliers. Delayed masks apply in the source
keyframe's coordinates.

The panel beside the current frame shows the latest successful segmentation
overlaid on its source keyframe. The keyframe and source frame IDs identify
the image independently of the current tracking frame. The preview can update
before its mask has been applied to the map.
