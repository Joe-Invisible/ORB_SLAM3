# RGB-D trajectory and reprojection comparison

Run the native player with `ORB_SLAM3_REPROJECTION_LOG=1` to collect optional
read-only diagnostics. The default is off. No loss, feature threshold, solver
weight, calibration or optimization result is changed by the logger.

- `reprojection_tracking.csv`: available single-camera pinhole MapPoint
  associations after tracking pose optimization and before late pointer cleanup.
  The tracker holds its map-update lock while these snapshots are recorded.
  Earlier-rejected solver proposals whose pointers are already gone are absent.
- `reprojection_frames.csv`: frame timestamp/ID, map ID, current tracking state
  and current pose. Initialization can return before the drawer update, so this
  file need not contain every input frame. `tracking.csv` remains the coverage
  authority.
- `reprojection_keyframes.csv`: surviving keyframe/MapPoint observations after
  mapping, loop closing and the viewer have stopped. These use final poses and
  final point coordinates, rather than mixing final points with online poses.

Pixel error is `sqrt((u_observed-u_projected)^2+(v_observed-v_projected)^2)` in
undistorted image pixels. `chi2_full` additionally includes ORB-SLAM3's virtual
right-image coordinate where used and weights the components by the keypoint
octave's inverse variance. Invalid/behind-camera projections remain marked in
the raw logs and are counted separately in the analysis.

Example, from the repository root with the existing analysis environment:

```bash
../evo-env/bin/python project/analysis/compare_rgbd_runs.py \
  --groundtruth ../datasets/rgbd_dataset_freiburg3_walking_xyz/groundtruth.txt \
  --run Unfiltered ../experiment_results/tum_walking_xyz_comparison_20261105/baseline \
  --run Filtered ../experiment_results/tum_walking_xyz_comparison_20261105/filtered \
  --run Filtered-original ../experiment_results/tum_walking_xyz_native_20261105 \
  --output ../experiment_results/my_rgbd_evaluation
```

Use a new output directory. A run without reprojection logs is still evaluated
for trajectory accuracy. The script uses evo for timestamp association and
rigid alignment, plus NumPy, SciPy, pandas and Matplotlib already in `evo-env`.

ATE is translational RMSE after independent SE(3) alignment with **no scale
correction**, on common tracking-OK timestamps matched to ground truth within
10 ms. If map IDs change, only the longest common stable-map interval is scored
and the number of common segments/coverage is reported. This prevents silently
treating unrelated map coordinate systems as one trajectory.

RPE uses the standard relative SE(3) error, with translation norm in metres and
rotation angle in degrees. The default is one second, choosing one nearest
endpoint per start within 20 ms, using overlapping source-time pairs shared by
all runs. No trajectory interpolation or temporal offset fitting is performed.
Consecutive matched-frame RPE is also saved; gaps above 100 ms are excluded from
that supplementary statistic. These are not per-metre drift measures.

Outputs include numeric summaries, per-frame errors, per-MapPoint residual
summaries and PNG/PDF figures. Final per-point CDFs require observations from at
least two keyframes, avoiding trivial one-view depth-created points. Statistics
for all points and for at least two/three keyframes are retained in CSV.

Interpret residuals alongside pose accuracy: accepted inliers are a selected
population, and filtering changes both the observations and the map. Small
residuals are internal consistency rather than independent ground truth. A
single unfiltered trial does not establish repeatability. Online CPU inference
also changes frame-delivery cadence and mapper scheduling versus a genuine
inference-disabled baseline; this comparison is not a cadence-controlled ablation.

## Map visual comparison

`visualize_rgbd_maps.py` renders matching scene views, uncropped full extents,
and a static-region close-up. For example, from the repository root:

```bash
../evo-env/bin/python project/analysis/visualize_rgbd_maps.py \
  --dataset ../datasets/freiburg3_walking_xyz_rgbd_ready \
  --run Unfiltered ../experiment_results/tum_walking_xyz_comparison_20261105/baseline \
  --run Filtered-640 ../experiment_results/tum_walking_xyz_comparison_20261105/filtered \
  --run Filtered-320 ../experiment_results/tum_walking_xyz_comparison_20261105/filtered_320_threads8 \
  --reference-frame 1 --static-region 175 170 470 315 \
  --output ../experiment_results/my_map_visual_comparison
```

Use a new output directory. These views currently require single-map runs with
map ID 0 and online/final reprojection logs. The script applies each run's rigid ATE
alignment on shared ground-truth-associated poses to its complete PLY, after
accounting for the trajectory's first-keyframe normalization. There is no ICP,
scale fitting, downsampling or outlier removal. Exported aligned PLY files keep
every vertex; figure crops and their counts are explicit.

By default, the detail view selects accepted, valid, non-bad tracking
associations inside the RGB rectangle in the exact same source frame for every
run (1 microsecond tolerance for serialized timestamps). It follows their
map/landmark IDs into the final valid keyframe observation log and uses their
final positions. Shared bounds include all those selected positions and the
reference patch. Hollow gray image markers identify selected IDs absent from
the final observation log; these can include culled or replaced landmarks.
Their final positions are unavailable through that ID, so only retained IDs
appear in the 3D panels. Per-run selection CSVs preserve both sets and the
retained IDs' final coordinates and residuals. This selection follows recorded
image associations; physical correspondence is not independently certified.

The reference patch uses registered depth and the nearest ground-truth camera
pose. This noisy single-frame sample helps interpret the scene. Point colors
show final per-landmark reprojection RMSE, an internal consistency measure.
PNG/PDF figures, aligned PLYs and the alignment/selection definitions are saved.
Use `--detail-selection spatial` to reproduce the older detail view, which
selects points by their final positions inside the reference patch's 3D box.

For a side-on snapshot of the desk and foreground, use
`render_map_side_view.py` with the same `--run LABEL DIRECTORY` arguments and
an unused `--output` directory. It exports a comparison and individual PNG/PDF
snapshots. Each cloud is normalized to its first surviving keyframe, which must
have the same source timestamp in every run. The view looks along camera X,
with camera Z horizontal and negative camera Y vertical. Defaults are
`--horizontal-limits 0.5 4.5 --vertical-limits -1.5 1.75 --point-size 1.5`.
Every saved vertex is projected; points outside that shared image viewport are
clipped, with visible/total counts shown. These views use the initial camera
frame to inspect local reconstructed shape; the earlier figures use global
trajectory alignment to ground truth.

## Geometry accuracy and sparse coverage

`evaluate_rgbd_geometry.py` evaluates all exported map vertices against one
shared estimated static reference. It uses a sampled RGB-D view (`--frames`),
a completed native mask cache (`--masks`), `--groundtruth`, `--settings`, and
the existing visualization `--alignment` JSON. Supply a new `--output` path.
For the initial evaluation, `geometry_evaluation/reference_frames/camera.csv`
contains every fifth RGB-D input. Generate masks for this view with
`generate_semantic_masks`, using the 640 model, confidence 0.20 and dilation 5.
The exact cache policy and input paths are retained in `metrics/evaluation.json`.

Depth is registered to RGB, divided by 5000, and back-projected using TUM3
intrinsics. Reference camera poses use linear position interpolation and
quaternion SLERP at each depth timestamp. Missing GT coverage or pose gaps over
50 ms are skipped. Reference masks are bound to the RGB source timestamps and
decoded-image hashes. Default reference processing samples every fourth pixel,
keeps depths from 0.3 to 5 m, excludes person masks and depth discontinuities,
and fuses 2 cm voxels. Each retained voxel requires observations from at least
three different frames spanning at least 0.5 seconds. Per-frame voxel centroids
contribute equally, preventing many pixels in one frame from inflating support.

Accuracy is Euclidean nearest-reference-voxel distance. Primary accuracy
statistics use landmarks assessable in at least three sampled views: inside
the camera and depth range, on valid unmasked depth, and at or in front of the
observed surface within 5 cm. Points hidden behind a surface are occluded in
that view. The assessable counts/fractions are essential because the evaluated
subsets differ across runs. Supplementary distances retain every map point.
Distances outside reference coverage cannot alone establish geometric error.

Coverage is the fraction of reference voxels with any exported map point
within 2/5/10/20 cm. This measures sparse landmark coverage of the observed
reference, with equal weight per occupied voxel; it is not reconstructed mesh
area or completeness of the entire room. No ICP, scale fitting or point
removal is applied to map exports. Accuracy CSVs retain all map vertices,
visibility counts and distances; coverage CSVs retain every reference voxel.

Interpret these as depth-reference comparisons: the reference is noisy,
incomplete, and based on the same depth sensor used by RGB-D SLAM. Person
exclusion also uses the same segmentation model as one evaluated filter.
Temporal support reduces transient contamination but does not guarantee a
fully static scene. The masks and camera poses should be inspected before
using the results as evidence in a report. The geometry scores include pose
drift as well as local reconstruction error under the fixed ATE alignment.

To measure sensitivity to person exclusion in assessability, repeat the same
geometry command with `--assessability-person-mask ignore` and a new output
directory. The default is `apply`. Reference fusion always excludes person
pixels; ignoring masks changes only depth eligibility for projected landmarks.
Depth quality, range, visibility and support requirements stay fixed. Verify
that the reference and coverage outputs match the original evaluation before
comparing the expanded assessable populations.

`evaluate_foreground_clutter.py` supplements this with clear-view depth
conflicts. For the recorded check, supply
`--evaluation-json <geometry_evaluation/metrics/evaluation.json>` and
`--reference-indices 55 60 65 --image-region 100 185 620 420 --output NEW_DIR`.
Indices refer to the sampled reference `camera.csv`; the RGB windows must be
visually checked for unobstructed background. No person masks are used. All
final-map vertices remain eligible, under the existing trajectory alignment.
For each view, points project into that window and receive the existing
depth-range/boundary checks. A positive gap is measured depth minus landmark
camera Z. The default repeated-conflict count requires a gap greater than
5/10/20 cm in at least three views. The 10 cm threshold is the reported primary
check. Counts include all-view checked points and all-map denominators; no
depth or projection coverage leaves a point unverified. CSVs retain every map
vertex and each view's signed gap, with NaN for unavailable checks.
