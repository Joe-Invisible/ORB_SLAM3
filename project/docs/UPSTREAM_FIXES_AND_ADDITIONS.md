# Upstream bug fixes and project additions

State of 1 January 2027, branch `experiment/vi-init-scale`.

This document covers two things:

1. **Bugs in upstream ORB-SLAM3** that this project found, how each was fixed, and what evidence supports the fix.
2. **Project additions** that gave a clear improvement, with their settings, gains and costs.

It also reports how well the system works at present and where it can be used. It ends with the options that did not help and the problems that remain open.

## How to read this document

**Upstream** means ORB-SLAM3 commit `4452a3c` (branch `master`). Line numbers of bugs refer to that commit. Fixed code is named by function, because its line numbers change.

**Fixes are always active.** They have no setting. The later ones carry the comment `Project fix` in the source.

**Additions that change the estimate are off by default.** They are switched on in the settings file.

**Evidence** folders are in `~/slam/experiment_results/`. Each one contains the run script, the scores and an `EVALUATION.md`, `PLAN.md` or `FINDINGS.md`.

### Terms

| Term | Meaning |
|---|---|
| Position error | RMSE after rigid alignment (SE(3)), in metres. The map size is not corrected, so a wrong size counts as error. |
| Size | Estimated length divided by true length. 1.01 means 1 % too large. |
| t_rel | KITTI drift: average position error over sections of 100-800 m, in % of their length. |
| Keyframe | An image that the system keeps in the map. |
| BA | Bundle adjustment: joint optimization of camera poses and map points. |
| VIBA 1, VIBA 2 | The two inertial BAs over the whole map that upstream runs about 5 s and 15 s after the first IMU initialization. |
| Reset | The map is thrown away and started again. |

"Good" KITTI run: t_rel at most 1 %, size within 1 %, start within 20 s, and more than 98 % of the drive covered.

Runs are in real time and differ from each other. Compare numbers only within one table: different tables may use another camera, build or machine load.

## Overview

### Upstream bugs

| # | Bug | Effect | Fixed in | Evidence |
|---|---|---|---|---|
| 1.1 | Wrong sign in the bias prior | Map shrinks to a third | `b395853` | Unit test, runs |
| 1.2 | Map partly left in the old scale after an inertial BA | Tracking lost | `b395853` | Runs |
| 1.3 | Tracking uses the unfinished first IMU estimate | New map lost | `7fa0f62` | 65 short runs |
| 1.4 | Map reset counted as a relocalization | Start delayed by 40-65 s | `3ebb93a` | Runs |
| 1.5 | IMU gaps are not integrated | Crash, heading jumps | `cb4a1b0`, `f1f95f2` | Unit test, runs |
| 1.6 | New map started during `InitializeIMU` | Crash | `0763ec6` | Backtrace, code |
| 1.7 | Loop correction turned about the map origin | Position off by up to 6 m | `c87a74d` | Prediction and runs |
| 1.8 | Keypoint coordinates of the image pyramid | Up to 2.2 px off | `f9bfde6` | Unit test |
| 1.9 | Saving and loading a map (several bugs) | Crashes, duplicate maps | `427a683` | Partly tested |
| 1.10 | Same map point drawn three times in the Sim3 solver | Rare crash | `5b42e3f` | Recorded input, unit test |
| 1.11 | Smaller fixes | See section | several | See section |

### Additions with a clear improvement

| # | Addition | Main gain | Setting |
|---|---|---|---|
| 2.1 | Bias prior in VIBA 2 | KITTI 06: 12-334 m to 2.9-4.9 m | `IMU.VIBA2AccBiasSigma` |
| 2.2 | Fewer points required before IMU start | KITTI 10 starts at 2.8 s | `IMU.PreInitMinInliers` |
| 2.3 | Windowed visual-inertial BA | KITTI 10: 3.2-6.3 m to 1.2-1.9 m | `IMU.WindowedBA` |
| 2.4 | Only the newer half of the window is updated | KITTI 06: 2.9-3.3 m to 1.3-1.5 m | `IMU.WindowedBAUpdateKeyFrames` |
| 2.5 | Published recalibration of the KITTI cameras | Image-only 06: 17.8 m to 0.75 m | settings file |
| 2.6 | Scale check at the IMU start | Masked 06: 106-145 m to about 3 m | `IMU.InitScaleGate` |
| 2.7 | Rejecting points on people | Bonn: up to 0.93 m to 0.03 m | player option |
| 2.8 | Object tracking with depth | 43 tracks to 8 | player option |
| 2.9 | Heavier heading weight in the loop correction | 4Seasons countryside: 111 m to 28 m | `LoopClosing.HeadingInformation` |

2.1 to 2.5 and 2.9 together form the current best KITTI settings, `project/config/kitti_mono_imu_gray/settings.yaml`.

---

# Current performance and suitability

Measured on 1 January 2027 with the current code, one camera and an IMU, in real time. "Present settings" means `project/config/kitti_mono_imu_gray/settings.yaml`, or the same options with the calibration of the other dataset.

## In short

| Use | Verdict | Expected error |
|---|---|---|
| Car, normal roads with turns and speed changes | Usable | 0.5-1.3 % drift (KITTI), median 2-11 m after 2-4 km (4Seasons) |
| Car, long country road | Limited | 24-44 m after 6.6 km |
| Car at steady speed (motorway, short straight drives) | Not usable where metric size matters | 8-9 % drift |
| Wet or dirty windscreen | Not usable | The map breaks |
| Indoor room, hand-held | Good | About 1 cm |
| Indoor corridor with a phone | Unproven | Size about right, tracking not reliable (older code) |
| Many or large moving objects close by, one camera and IMU | Not usable without masks | 2-12 m instead of 0.1 m |
| People in a room, RGB-D camera with masks | Good | 2-4 cm |
| People moving large objects, RGB-D camera with masks and depth comparison (2.10) | Good while part of the room is visible | 1-3 cm; tracking pauses while the room is hidden |

**For the project:** the visual-inertial base is good enough to build on. Its remaining failures come from missing information (steady speed), bad images (wet windscreen) and moving objects. More tuning of the windowed BA would not solve these.

## Outdoor

**KITTI**, five runs per sequence on the cluster (`kitti_state_20270101`):

| Sequence | t_rel median (range), % | Position error median (range), m | Good runs |
|---|---|---|---|
| 00 | 0.92 (0.84-0.96) | 2.9 (2.4-3.0) | 5 of 5 |
| 01 | 9.46 (8.55-9.82) | 87.7 (78-89) | 0 of 5 |
| 02 | 0.92 (0.82-1.05) | 4.7 (3.6-5.9) | 3 of 5 |
| 04 | 7.82 (6.54-8.63) | 8.5 (7.9-10.1) | 0 of 5 |
| 05 | 0.58 (0.45-0.79) | 1.6 (0.9-2.5) | 3 of 5 |
| 06 | 0.58 (0.56-0.81) | 1.3 (1.2-3.9) | 5 of 5 |
| 07 | 0.45 (0.41-0.48) | 0.5 (0.5-0.6) | 5 of 5 |
| 08 | 1.31 (1.26-1.42) | 7.3 (6.6-7.7) | 0 of 5 |
| 09 | 0.73 (0.68-0.78) | 2.2 (1.6-2.3) | 5 of 5 |
| 10 | 0.82 (0.78-0.93) | 1.6 (1.5-1.9) | 5 of 5 |

- 31 of 50 runs are good. On the laptop, 20 of 21 runs on 00, 02, 05, 06, 07, 09 and 10 are good (`overnight_20270101`).
- 01 and 04 are driven at nearly constant speed. The IMU then says little about the size.
- 08 misses the limit of 1 % every time. The reference poses of its first 10 s contain an error, which explains only part of this.
- The five runs of a sequence start at the same moment on one computer, so their spread is probably too small.

**4Seasons**, three runs per drive on the laptop (`overnight_20270101`), another car and camera:

| Drive | Length | Position error, m | Error / length | Published DM-VIO, m |
|---|---|---|---|---|
| business_campus_1 | 3.0 km | 1.6, 2.1, 6.0 | 0.07 % | 5.6 |
| neighborhood_1 | 2.1 km | 5.4, 5.7, 6.2 | 0.27 % | 2.9 |
| office_loop_1 | 3.8 km | 4.1, 11.0, 17.3 | 0.29 % | 8.1 |
| countryside_1 | 6.6 km | 23.6, 31.5, 44.1 | 0.48 % | 60 |
| city_loop_1 (rain) | 10.8 km | Breaks in every run (31 December) | | |

- The size is within 2.1 % on the first four drives. By the 1 % rule used for KITTI, only one of the twelve runs is good: the local drift is 0.9-4.9 %.
- `office_loop_1` starts late, after 38-105 s.
- The published values come from another evaluation without loop closure. They give the order of magnitude only.

**Against published monocular-inertial systems on KITTI**, t_rel in %:

| System | 05 | 07 | 10 |
|---|---|---|---|
| This project (with loop closing; developed on 05, 06 and 10) | 0.58 | 0.45 | 0.82 |
| DB-VIO, learned (arXiv 2607.22123) | 1.49 | 1.31 | 1.30 |
| ORB-SLAM3 mono-inertial without loops, same source | 35.87 | 5.76 | 4.56 |

Sequence 10 has no loops, so it is the fairest comparison.

## Indoor

Position error of the keyframes (`indoor_20270101`):

| Sequence | Options off | Present settings |
|---|---|---|
| TUM-VI room 1 | 0.56 cm (0.54-0.59) | 0.98 cm (0.85-1.00) |
| TUM-VI room 2 | 0.62 cm (0.53-0.91) | 0.59 cm (0.44-0.68) |

- The outdoor options also work in a room. They cost up to 0.5 cm in room 1, so a room is better served with them off.
- Unmodified ORB-SLAM3 reaches the same level (0.5-1.0 cm, `tumvi_upstream_20261221`). Fix 1.3 removes most map resets at the start: 7 of 13 short runs without it, 1 of 52 with it.
- **Phone in the corridor** (213 s, code of 20 December, no reference): healthy maps measure the two legs as 61 m and 46-52 m, about 60 m and 50 m on satellite images. But several runs lost the map once or more. The recording has not been run with the current code.
- Both rooms are small and always in view. Longer indoor walks with a reference have not been tested.

## Moving objects

| Data | Without masks | With masks |
|---|---|---|
| VIODE, simulated flight, no traffic | 0.06-0.12 m, one of six runs 1.5 m | |
| VIODE, heavy traffic | 2.7-11.8 m | Perfect masks: 0.04-0.22 m in 19 of 20 runs. Own detector: 0.04-0.44 m (parking lot), 0.14-1.9 m with one failure (city) |
| Bonn RGB-D, people in a room | up to 0.93 m | 0.02-0.04 m |
| TUM `walking_xyz`, RGB-D | 0.73 m | 0.015 m |
| Bonn RGB-D, people move a large box | 0.56 and 0.84 m | Person masks: 0.27 and 0.57 m. Person masks and depth comparison (2.10): 0.02 m. Perfect masks: 0.01-0.03 m. Tracking is lost for 4-6 s in both cases |
| OpenLORIS, KITTI (monocular) | | No consistent gain |

- Low and medium traffic did no harm in VIODE (25 December).
- The failure comes at one moment: a vehicle passes close by while the camera moves slowly. Its features then agree with each other, so the outlier rejection keeps them.
- The run with 1.5 m has no traffic. It loses tracking in a fast turn, a weak spot of that flight that also caused both failures with masks.

The rows with masks are from November and December, except the one with the box (`rgbd_baseline_20270101`). A repetition of the Bonn and TUM runs on 1 January gave about the same errors with masks (within 1.3 cm).

## Computing time

On the laptop, with three runs side by side, tracking takes 14-25 ms per image (median; 95 % below 20-40 ms). The windowed BA takes 0.3-0.4 s (median, at most 2.1 s) in its own thread and does not hold up tracking.

## What works, and why

1. **Correct input came first.** The published recalibration of the KITTI cameras reduced the image-only error on 06 from 17.8 to 0.75 m without any new code. Unhandled gaps in the IMU data crashed the system on 05 and broke the map of 00 (fix 1.5).
2. **Upstream bugs were expensive.** The wrong sign in the bias prior shrank maps to a third. Tuning around such a bug would have been wasted.
3. **Local correction in its own thread.** The windowed BA (2.3, 2.4) keeps the size right on long drives without holding up tracking.
4. **Loop closing only helps if it bends the map in the right way** (fix 1.7, option 2.9).
5. **Masks help only when moving objects cause the error.** They fail when the detector does not know the object. With a depth camera, the depth comparison (2.10) closes this gap.

What did not help is in Part 3. Most of these options moved the size error from one place to another. None of them added information.

## Next steps

**Direction chosen on 1 January 2027: indoor scenes with moving objects, with an RGB-D camera.** An IMU can only tell the size of the map while the motion changes enough, and no single setting worked for all drives. A depth camera measures the size directly in every image.

1. **Baseline: done** (`rgbd_baseline_20270101`, 84 runs). With person masks, the error is 0.02-0.04 m on TUM and eight Bonn recordings.
2. **Unknown moving objects: solved on the two recordings we have.** The depth comparison (2.10) finds the large box without knowing what it is. Together with person masks, it is as accurate as perfect masks. Still open:
   - recordings that were not used for the development;
   - the 4-6 s in which the object hides the room. An earlier restart saves only about 1 s. An IMU could bridge this time, and OpenLORIS has recordings with one.
3. **Depth error.** On OpenLORIS, the path is about 10 % too long on `market1-1` and about 10 % too short on `cafe1-1`. Find out whether the camera or the calibration causes this.
4. **Learned depth.** Replace the measured depth by depth estimated from single images, on the same recordings. This would bring the method back to an ordinary camera.

**Set aside, not ruled out:**

- **IMU check of the image motion.** Offline, the camera motion predicted by the IMU separated close vehicles well in both critical moments of VIODE: 96-100 % of the vehicle's features were flagged, and 0.6-4.6 % of the static ones, with a limit of 2 px chosen afterwards. VIODE is simulated, and a phone IMU is much noisier.
- **Sub-pixel alignment of matched keypoints.** Offline on KITTI 05, it halves the shrinking of the map along a BA window (1.6 to 0.7 %). Its cost in real time and its gain in the running system are unknown.
- **Uncertainty as an output.** The BA already ranks its windows correctly by how well they know the size. A warning "size not reliable" would cover steady driving.

---

# Part 1: Upstream bugs and their fixes

## 1.1 Wrong sign in the bias prior

**Where:** `src/G2oTypes.cc:762-774`, `EdgePriorAcc::linearizeOplus` and `EdgePriorGyro::linearizeOplus`.

**Symptom.** VIBA 1 could shrink a correct map to a third of its size. The full inertial BA often stopped after one iteration.

**Cause.** A bias prior should keep the IMU bias near an expected value. Its error is `prior - bias`, so the derivative with respect to the bias is `-I`. Upstream uses `+I`. The optimizer therefore moves the bias away from the prior, the cost rises, and the step is rejected.

**Fix.** The derivative is now `-I` in both functions.

**Verification.**

- `project/tests/test_bias_prior_edges.cc` compares the derivative with a numerical one and runs a small optimization. It fails with the upstream sign and passes with the fix.
- KITTI 06, scale check with multi-start (section 2.6): runs with more than 5 m error fell from 1 of 6 to 0 of 12.

**Side effect.** The sign fix alone was not enough: a BA that now works can change the map size strongly, which exposed bug 1.2. With both fixed, KITTI 06 became *worse* with upstream settings (12-334 m instead of 3.9-6.8 m). The first map now survives, so VIBA 2 runs before the car has turned. Section 2.1 solves this.

**Evidence:** `bias_prior_sign_fix_20261223`.

## 1.2 Map partly left in the old scale after an inertial BA

**Where:** `src/LocalMapping.cc`, end of `InitializeIMU`.

**Symptom.** Tracking was lost directly after an inertial BA that changed the map size. The next frame matched 0-1 of about 565 map points.

**Cause.** Two parts of the map were not updated:

- Each map point stores the range of distances from which it can be recognized. Upstream moves the points after the BA but keeps the old range.
- Keyframes and points created *while* the BA ran are moved, but not scaled. Their distances and speeds stay in the old scale.

**Fix.**

- `UpdateNormalAndDepth()` is called for every point after the BA.
- `ScaleChangeOfBA()` measures the scale change on the ten newest optimized keyframes. The change is applied to newer keyframes, points and the frames held by the tracker. This applies to monocular mode only.

**Verification.** In one test, a VIBA 1 result that changes the scale strongly was injected on purpose:

| Version | Result |
|---|---|
| Before all fixes | 2 of 4 runs failed (510 and 631 m) |
| Sign fix (1.1) only | 4 of 4 lost tracking |
| With the point ranges updated | 2.2-3.6 m, 4 of 4 |
| With both parts | 1.3-2.4 m, 4 of 4 |

Stereo-inertial KITTI 06 and TUM-VI rooms 1 and 2 kept their accuracy.

**Evidence:** `bias_prior_sign_fix_20261223`.

## 1.3 Tracking uses the unfinished first IMU estimate

**Where:** `src/LocalMapping.cc`, `InitializeIMU`.

**Symptom.** On TUM-VI room 1 the map was often reset just after the first IMU initialization.

**Cause.** The first IMU estimate keeps the camera poses fixed. If the camera hardly moved while the map was created, these poses are poor, and the map gets 0.1-0.5 of its true size. The full BA that follows repairs this. Upstream lets tracking continue with the poor estimate in the meantime. The number of tracked points falls from about 270 to 10-50, and below 15 the map is reset.

**Fix.** Tracking waits until the BA result has been applied (`firstInitLock`). This happens once per map and takes 0.11 s (median, at most 0.48 s in 39 runs).

**Verification.** First 12 s of room 1:

| Version | Runs with a reset |
|---|---|
| Before (with 1.1 and 1.2 fixed) | 7 of 13 |
| With the wait | 1 of 52 |

Four full runs of room 1 with upstream settings had no reset and 0.55-0.66 cm keyframe error.

**Remaining.** In one of 52 runs, the BA did not repair the map.

**Evidence:** `first_imu_init_wait_20261223`.

## 1.4 Map reset counted as a relocalization

**Where:** `src/Tracking.cc:3915`, `ResetActiveMap`.

**Symptom.** On KITTI 10 the final map started only after 40-65 s, following 61-111 resets.

**Cause.** After a relocalization, upstream demands at least 50 tracked points for one second as a safety check. `ResetActiveMap` marks a reset as a relocalization, so every new map had to pass this check. A map that failed was reset again, which restarted the check. In its other map-creation functions, upstream has already commented out the same line.

**Fix.** The assignment was removed.

**Verification.** The effect shows only together with a lower point limit (section 2.2), because the normal limit before the IMU start is also 50:

| KITTI 10 | First pose of the final map | Resets |
|---|---|---|
| Before | 40.5-62.2 s (8 runs) | 61-106 |
| Fix, limit 50 | 63.9 s (1 run) | 108 |
| Fix, limit 30 | 2.8 s (6 of 6 runs) | 1 |

With the limit at 50, accuracy on KITTI 06 did not change.

**Evidence:** `reset_not_reloc_20261224`.

## 1.5 IMU gaps are not integrated

**Where:** `src/Tracking.cc:1636-1641` and `1677-1681`, `PreintegrateIMU`.

**Symptom.** KITTI 05 crashed at 156 s, where the IMU recording has no data for 1.6 s. KITTI 00 has eight gaps of 1.5-1.7 s.

**Cause.** If no IMU sample belongs to a frame, upstream returns without a result. The frame then has no link to the last keyframe, and the pose optimization follows a null pointer. Skipping such frames would also be wrong, because their time would be missing from the motion.

**Fix, part 1** (`cb4a1b0`). The time between two frames is always integrated completely. If no sample arrives for more than five sample periods, the last one is held. That step gets the much larger noise of a gap: 0.2 rad/s/√Hz and 1.0 m/s²/√Hz. The images then determine the motion.

**Fix, part 2** (`f1f95f2`). A car can turn during a gap. On KITTI 00, the held sample was wrong by up to about 30 deg/s, and the heading jumped by 5-17 deg. `HoldTrackedRotation()` now takes the turning rate from the last two tracked frames.

**Verification.**

- `project/tests/test_imu_gaps.cc` checks the noise and that the gap mark survives merging, copying and saving.
- KITTI 05 runs to the end. The windowed BA over the gap gives a size of 1.002.
- KITTI 10 with an artificial gap of 1.6 s in an 80 deg turn: no lost frame, and a heading error of 0.7 deg over the gap (0.4 deg without the cut).
- KITTI 00, three runs: t_rel was 2.5, 2.8 and 84 % with part 1 only, and 0.9-1.0 % with part 2.

Recordings without gaps are integrated as before.

**Limits.** The noise values come from gaps cut into KITTI 05, 06 and 10. Loading map files from before this change is supported in the code but was not tested.

**Evidence:** `kitti_mono_imu_05_20261225`, `kitti_unseen_20261227`.

## 1.6 New map started during `InitializeIMU`

**Where:** `src/LocalMapping.cc:1173-1421`, `InitializeIMU`. Line 1421 sets the tracking state.

**Symptom.** Segmentation fault in `TrackReferenceKeyFrame` shortly after VIBA 2.

**Cause.** The function runs in the mapping thread while tracking continues:

1. VIBA 2 starts on map 0.
2. Tracking loses map 0 and creates map 1. Its state is `NO_IMAGES_YET`, and it has no reference keyframe.
3. VIBA 2 ends and sets the tracking state to `OK`.
4. The next frame is treated as normal tracking and uses the missing keyframe.

The function also asked for the *current* map at every step. In this situation, the correction would go to the wrong map.

**Fix.**

- The whole function works on the map of the keyframe that triggered it.
- The tracker is updated only while it still uses that map (`IsTrackingMap()`).
- Waiting keyframes of another map are kept.

**Verification.** The crash was reproduced once in two attempts under a debugger, and the backtrace matches the sequence above. The crash depends on timing, so there is no test that triggers it reliably. It has not been observed since.

**Evidence:** `irtsp_nie_corridor_preinit_20261220/gdb_viba2_crash`.

## 1.7 Loop correction turned about the map origin

**Where:** `src/LoopClosing.cc:160-162` (map merge) and `248-250` (loop).

**Commit:** `c87a74d`.

**Symptom.** On the 4Seasons drive `office_loop_1`, closing a loop made the result worse: 51 m error with loops and 17 m without (medians of three runs).

**Cause.** With an IMU, gravity fixes the tilt of the map. Upstream therefore removes pitch and roll from a loop correction and keeps only the heading. It leaves the translation unchanged, but the translation was calculated to also compensate for the pitch and roll. As a result, the removed tilt acts like a rotation about the map origin. Its effect grows with distance: 0.5 deg at 600 m moves the camera by about 5 m. The matches with the old part of the map are then lost.

**Fix.** `KeepOnlyYaw()` removes pitch and roll but keeps the corrected camera position. It is used for loops and merges.

**Verification.** The explanation predicts the height error at the loop keyframe. Prediction and measurement agree:

| Loop | Predicted | Measured |
|---|---|---|
| office 1 | 5.87 m | 5.78 m |
| office 2 | 1.83 m | 1.86 m |
| office 3 | 0.51 m | 0.59 m |
| neighborhood | 1.30 m | 1.33 m |

With the fix, the error is 0.00-0.24 m in four runs. The removed tilts in those runs would have caused 1.6-6.3 m.

Position error of the whole drive, medians of three runs. The "before" and "after" columns also differ in the pause rule of section 2.3:

| Drive | Before | After |
|---|---|---|
| office_loop_1 | 51.4 m | 8.8 m (5.9, 8.8, 49.9) |
| neighborhood_1 | 4.6 m | 4.8 m |
| countryside_1 | 112 m | 111 m |

KITTI 00, 02, 05, 06, 07 and 09 stay within 10 % of their earlier largest t_rel.

**Limits.** One of three office runs still failed after the loop, for another reason (see Part 4). The map-merge path was never triggered in these tests.

**Evidence:** `loop_bend_20261229/PLAN.md`.

## 1.8 Keypoint coordinates of the image pyramid

**Where:** `src/ORBextractor.cc:1143-1150`.

**Symptom.** Keypoints found on reduced images were up to 2.2 px off on KITTI images.

**Cause.** Features are detected on eight smaller copies of the image. Upstream converts their positions back with the nominal factor `1.2^level`. This ignores that the copies are rounded to whole pixels, and that resizing aligns the image borders and not the pixel centres.

**Fix.** `LevelToImage()` and `ImageToLevel()` use the actual image sizes and pixel centres. Stereo matching uses the same functions.

**Verification.** `project/tests/test_orb_pyramid_coordinates.cc`: the largest error is below 0.04 px, against up to 2.4 px with the upstream formula. The reprojection cost of exported BA windows falls by 3.5 %.

**Effect on trajectories.** None that is consistent, in 40 runs on KITTI (monocular, monocular-inertial, stereo) and TUM-VI. The fix is correct, but it is no accuracy gain.

**Evidence:** `keep_mid_window_orb_fix_20261225`.

## 1.9 Saving and loading a map

All fixed in `427a683`, during the work on iPhone recordings.

| Bug (upstream location) | Fix |
|---|---|
| Saving starts while mapping threads still run. The wait is commented out (`System.cc:534`). | `Shutdown` waits for all threads. |
| Clean-up while saving removes points from the container it iterates over (`Map.cc:393`, `MapPoint::PreSave`). | It iterates over a copy. |
| Maps already merged into another map are saved again (`Atlas.cc:316`). | Only valid maps are saved. Old files are cleaned when loaded. |
| `ChangeParent` uses a missing parent (`KeyFrame.cc:498`). | The null case is handled. |
| Six trajectory loops follow parents without checking that they exist (`System.cc`, from line 609); so does `Tracking::UpdateFrameIMU`. | `ResolveTrajectoryReference()` stops at a missing parent. |

**Verification.** `project/tests/test_trajectory_reference.cc` covers the last two rows. The first three have no separate test. They can be checked by hand with the player's `--check-atlas` option.

**Details:** `README_irtsp_vio.md`.

## 1.10 Crash in the Sim3 solver

**Where:** `src/Sim3Solver.cc:367`, `Sim3Solver::ComputeSim3`. The solver runs whenever the system looks for a loop or for an older map to merge with.

**Symptom.** The program aborts with `SO3::exp failed! omega: -nan -nan -nan` while tracking is fine. In December this ended 2 of 9 runs on OpenLORIS `cafe1-2` and 1 run on Bonn `person_tracking2`.

**Cause.** The solver draws three matches at random and computes the rotation between the two views from them. ORB-SLAM3 sometimes attaches one map point to several features of a keyframe, usually the same corner at different image scales. If all three draws show the same map point, there is no rotation to compute. The length of the rotation axis is then zero, the division gives 0/0, and Sophus stops the program.

**Fix.** The solver assumes no rotation for such a sample. The sample finds few matching points and is dropped like any other bad sample.

**Verification.**

- Replays of `cafe1-2` with a diagnostic copy of the solver recorded two such samples in 13 runs. Both runs continued to the end with the fix. In one of these replays, 11 % of the solver calls contained a repeated map point.
- `project/tests/test_sim3_rotation.cc` contains one of the recorded samples. It passes with the fix and aborts with the upstream code.

**Not changed:** the repeated map points themselves. They also count more than once as matches when a loop is checked. Whether this affects accuracy has not been tested.

**Evidence:** `rgbd_baseline_20270101/crash`.

## 1.11 Smaller fixes

| Bug | Fix | Verification |
|---|---|---|
| `KeyFrame::EraseMapPointMatch` and `SetBadFlag` access the point list without its lock. | Lock added (`fad4663`). | By code review. No failure was traced to it. |
| `Frame` returns early if an image has no keypoints, which leaves its data incomplete (`Frame.cc:320`). | Bookkeeping is completed (`45a956e`). | `test_rgbd_feature_mask` for RGB-D. |
| `Settings` prints camera 2 for rectified stereo, which has none (`Settings.cc:554`). | Skipped (`b395853`). | Stereo-inertial KITTI 06 runs. |
| The scale derivative of `EdgeInertialGS` is correct only at scale 1. | Corrected in the project's own `EdgeInertialWindow`. **The upstream code is unchanged.** | `test_windowed_inertial_ba`. |

---

# Part 2: Project additions with a clear improvement

## 2.1 Bias prior in VIBA 2

**Setting:** `IMU.VIBA2AccBiasSigma: 0.00316` (m/s²; default 0 = upstream).
**Commit:** `3b88d07`.

**Problem.** The map size broke in the second U-turn of KITTI 06. VIBA 2 has no bias prior in upstream. While the car drives straight, a tilted map and a false accelerometer bias look the same. In a failing run, VIBA 2 added about 2 deg of tilt and hid it behind a false bias. After the U-turn, the two no longer cancel, and the false acceleration changes the map size.

**Solution.** VIBA 2 keeps a prior on the accelerometer bias. Its strength equals the one that upstream uses in VIBA 1.

**Result.** KITTI 06, with bugs 1.1 and 1.2 fixed:

| Configuration | Without prior | With prior |
|---|---|---|
| Upstream settings | 12, 31, 46, 334 m | 2.9-4.9 m (8 runs) |
| Scale check, multi-start | 17 of 20 at 1.4-3.7 m, others 8.5-65 m | 0.9-2.4 m (12 runs) |
| Same, with masks | 1.7-4.0 m (8 runs) | 1.5-3.3 m (4 runs) |
| Scale check, data from 31.5 s | 78, 88, 88 m | 1.3-2.7 m (4 runs) |

**Cost.** TUM-VI maps become up to 1 % too small. A sensor with a larger bias, such as a phone, needs a larger value. That has not been tested.

**Evidence:** `viba2_bias_prior_20261223`.

**Alternative.** `IMU.VIBA2MinTurning: 90` (`a505755`) delays VIBA 2 until the map has turned by 90 deg. It also fixed the runs with upstream settings (1.0-4.7 m, 8 of 8), but it does not help maps that start late. The best settings use the prior instead. Evidence: `viba2_min_turning_20261223`.

## 2.2 Fewer points required before the IMU start

**Setting:** `IMU.PreInitMinInliers: 30` (default 50 = upstream).
**Commit:** `b1e79e9`; it became effective with bug fix 1.4.

**Problem.** Before the IMU is initialized, upstream demands 50 tracked points, but only 30 in purely monocular mode. Few maps survive this at the start of a drive.

**Result.** KITTI 10 starts at 2.8 s instead of 40-65 s, and KITTI 06 at 6-8 s instead of about 9 s.

**Cost.** An early map contains more drift. Combined with the scale check (2.6), the error on KITTI 06 rose from 1.7-3.0 m to 3.9-5.7 m. The windowed BA (2.3) corrects this drift.

**Evidence:** `reset_not_reloc_20261224`.

## 2.3 Windowed visual-inertial BA

**Settings:**

```yaml
IMU.WindowedBA: 3             # 0 off, 1 log only, 2 whole map, 3 window only
IMU.WindowedBAKeyFrames: 100  # length of the window
IMU.WindowedBAInterval: 5.0   # seconds between two runs
```

**Code:** `project/inertial/WindowedInertialBA.*` (solver) and `project/inertial/WindowedInertialRefinement.cc` (connection to the map).

**Problem.** After VIBA 2, upstream refines the map size at most six more times, until about 75 s and only while the map has up to 200 keyframes. In a long drive with one camera, the size keeps drifting after that.

**Solution.** Every 5 s, a BA over the newest 100 keyframes estimates poses, points, speeds, biases and one explicit scale. It follows the pose graph BA of DM-VIO, without its marginalization. Gravity is held fixed; otherwise the BA exchanges gravity for accelerometer bias.

The method took four steps to become useful:

| Step | Commit | Effect |
|---|---|---|
| Rescale only the window, not the whole map | `06130db` | Corrections no longer damage older parts |
| Run the solver in its own thread | `d84775a` | Lost frames: 29 in 6 runs to 0 in 6 runs |
| Do not rescale road that was mapped before | `3db30e2` | Largest trajectory jump on KITTI 05: up to 3.7 m to 0.8 m |
| Recognize far points that stay in view | `bf2fd71` | See "Pause rule" below |

**Result** of the first step (before 2.4):

| | Without | With |
|---|---|---|
| KITTI 10, position error | 3.2-6.3 m (4 runs) | 1.2-1.9 m (3 runs) |
| KITTI 10, t_rel | 1.8-2.9 % | 0.8-1.0 % |
| KITTI 06, position error | 4.6-7.0 m (4 runs) | 1.9-2.5 m (3 runs) |
| KITTI 05, position error (with step 3) | 6.4, 6.8, 13.4 m | 3.6, 4.2, 4.5 m |

**Cost.** The solver needs 0.5-1.9 s per run in a second thread and locks the map for 4-13 ms. On TUM-VI room 1 it does not help: the map becomes almost 1 % too small. Use it for driving, not for rooms.

**Pause rule.** This corrects a mistake of the project (`3db30e2`), not of upstream. The BA pauses when more than 20 % of the points were seen long ago, because the car is then on known road. In open country, distant hills stay in view for long and were mistaken for known road. A point now counts only if it disappeared for at least half a window and then came back (`IsSeenAgain()`).

On the 4Seasons drive `countryside_1` without loop closing, the median error fell from 99 to 57 m, and t_rel from 5.6 to 3.8 %. KITTI is unchanged. The rule has no unit test yet.

**Evidence:** `windowed_ba_window_only_20261224`, `windowed_ba_thread_20261224`, `kitti_mono_imu_05_20261225`, `pause_rule_20261228`.

## 2.4 Updating only the newer half of the window

**Setting:** `IMU.WindowedBAUpdateKeyFrames: 50` (default 0 = whole window).
**Commit:** `670529b`.

**Problem.** With the windowed BA, KITTI maps were 1.4-2.1 % too large. The map shrinks by about 2 % per 100 m, but the BA has a single scale for the whole window. The older end therefore becomes too large and stays so.

**Solution.** Only the newest 50 keyframes take the result. The older half keeps its result from an earlier window, in which it was near the middle.

**Result.** Grey camera, published calibration (2.5):

| Sequence | Before | After | Size before | Size after |
|---|---|---|---|---|
| 05 | 2.8, 2.9 m | 2.1 m | 1.015 | 1.009 |
| 06 | 2.9, 3.3 m | 1.3, 1.5 m | 1.014-1.021 | 0.998-1.001 |
| 10 | 3.8-4.7 m | 1.3, 1.4 m | 1.017 | 0.994-0.995 |

The value 50 was chosen from an offline simulation before the runs.

**Remaining.** This removes the effect of the shrinking, not its cause. About 60-70 % of the shrinking comes from the image border: points near it can only be matched further inside. See `BorderMargin` in Part 3.

**Evidence:** `keep_mid_window_orb_fix_20261225`, `map_shrink_20261227`.

## 2.5 Published recalibration of the KITTI cameras

**Files:** `project/config/kitti_mono_imu_gray/settings.yaml` and `settings_2011_10_03.yaml`. **Commits:** `55673a6`, `eda6ee8`.

**Problem.** The rectified KITTI images still contain a small lens distortion. It makes the map size jump in every turn: the U-turns of KITTI 06 changed it by factors of 1.37 and 1.54.

**Solution.** The settings use the calibration published by Cvišić et al. (2021) for the left grey camera.

**Result.**

| | KITTI's calibration | Published calibration |
|---|---|---|
| Size change in the U-turns of 06 | 1.37, 1.54 | 0.99, 0.98 |
| 05 image-only (size corrected) | 9.1 m | 1.6 m |
| 06 image-only (size corrected) | 17.8 m | 0.75 m |
| 10 image-only (size corrected) | 7.7 m | 11.1 m |

**Limits.** With the IMU, the better calibration first exposed the oversize that 2.4 corrects. On 10, the wrong calibration had partly hidden the shrinking of the map. The image-only results are one run each, and later runs of 06 gave 0.75-1.86 m.

**Evidence:** `kitti_cvisic_gray_20261225`, `kitti_distortion_20261225`.

## 2.6 Scale check at the IMU start

**Settings:** `IMU.InitScaleGate` and `IMU.InitGateMultiStart`.
**Example:** `project/config/kitti_mono_imu_06/settings_gate_multistart.yaml`.
**Commit:** `b1e79e9`.

**Problem.** Upstream accepts the first IMU estimate even if it is far off. This is worst when masks remove the vehicles.

**Solution.** As in DM-VIO, the IMU is accepted only if a joint estimate from images and IMU measures the scale well. The estimate starts from several scales (1, 4, 16; Campos et al. 2020) and keeps the best result.

**Result.** KITTI 06, before the bug fixes of 1.1 and 1.2:

| | Upstream | With check |
|---|---|---|
| Without masks | about 4.8 m | about 3.4 m |
| With masks | 106-145 m | about 3.2 m |

All 12 runs started. One run without masks lost tracking after VIBA 2 and ended at 417 m. It is excluded from the average of 3.4 m.

**Limits.** The thresholds were chosen on KITTI 06, and neither of the two checks rejects every wrong scale. On TUM-VI the check changes nothing. The current best settings do not use it, because 2.1 to 2.4 give good results with an earlier start.

**Evidence:** `kitti_mono_imu_init_gate_20261222`, `tumvi_init_gate_20261222`.

## 2.7 Rejecting points on people

**Code:** `project/filtering/`; options are described in its `README.md`.

**Solution.** A segmentation network (YOLO11n-seg, 320×320) marks people, and their features are ignored. In the asynchronous mode it runs in its own thread, and each map point collects evidence over time.

**Result.** Bonn RGB-D Dynamic, median position error of three runs:

| Sequence | Unfiltered | Asynchronous masks |
|---|---|---|
| balloon | 0.069 m | 0.029 m |
| balloon2 | 0.242 m | 0.026 m |
| crowd | 0.431 m | 0.020 m |
| crowd2 | 0.931 m | 0.030 m |
| moving_nonobstructing_box | 0.273 m | 0.025 m |
| moving_nonobstructing_box2 | 0.037 m | 0.032 m |
| person_tracking | 0.728 m | 0.040 m |
| person_tracking2 | 0.930 m | 0.040 m (one of three runs crashed) |

**Limits.**

- The gain appears only if moving objects fill much of the image. On OpenLORIS and KITTI (monocular) there is no consistent gain.
- In simulated heavy traffic (VIODE, level `high`), perfect masks bring 19 of 20 runs back to the error without traffic. The project's own detector fails there when a truck fills the view.

**Evidence:** `bonn_semantic_20261218`, `openloris_semantic_20261218`, `kitti_mono_semantic_20261218`, `viode_unmasked_20261225`.

## 2.8 Object tracking with depth

**Code:** `project/object/`; player option `--object-matcher gaussian`.

**Solution.** Each object has a 3D position and speed, estimated by a Kalman filter. The first version compared only the overlap of image boxes.

**Result.** On TUM `walking_xyz`, with three people, the number of tracks fell from 43 to 8. A person hidden behind another one is recognized again.

**Limits.** One run on one sequence. One identity switch remains, and the assumed measurement noise is about ten times too large. Object tracking does not influence the camera trajectory.

**Evidence:** `object_tracking_20261215`, `object_tracking_gaussian_20261218`.

## 2.9 Heavier heading weight in the loop correction

**Setting:** `LoopClosing.HeadingInformation: 1.0e5` (1/rad²; default 0 = upstream weights, 1e3).

**Problem.** A loop closure spreads its correction over the whole map with a pose graph. Each edge keeps the distance and the heading between two keyframes. With upstream's weights, a small change of heading at many keyframes costs very little, so the graph closes the loop by bending the road. On the 4Seasons drive `countryside_1` (6.6 km, one loop at the end), this raised the error of the map from 63 to 106 m.

**Solution.** The rotation gets 100 times more weight: 0.18 deg now count like 1 m. The drift is then spread over the distances.

**Result.** Three runs each, both versions with fix 1.7 and the pause rule of 2.3:

| 4Seasons drive | Upstream weight | 1e5 |
|---|---|---|
| countryside_1 | 98, 111, 111 m | 25.6, 27.7, 31.2 m |
| office_loop_1 | 5.9, 8.8, 49.9 m | 5.4, 7.5, 10.0 m |
| neighborhood_1 | 3.7, 4.8, 5.1 m | 3.3, 5.0, 6.1 m |

KITTI 00, 02, 05, 06, 07 and 09 stay in their earlier range: t_rel 0.43-0.83 %, 8 of 8 runs good. The solver still converges within upstream's 20 iterations.

**Limits.** The value was chosen offline on a map of `countryside_1`, the drive that gains most. Another long drive with a late loop has not been tested. The option applies to all inertial modes, but only monocular-inertial was tested.

**Evidence:** `heading_weight_20261230`, `loop_bend_20261229`.

## 2.10 Finding moving objects by comparing depth images

**Setting:** `RGBD.MotionCheck: 1` (default 0 = off; RGB-D only). Use it together with the person masks of 2.7.
**Code:** `project/filtering/DepthMotionCheck`. **Test:** `test_depth_motion_check`.

**Problem.** Person masks miss objects that the network does not know. If people move a large box through the view, 0.25 and 0.64 m of error remain.

**Solution.** The tracker keeps the depth images of earlier views. A surface is moving if it is now in a place that earlier views saw to be empty. Places that were hidden before count as unknown, so uncovered parts of the room are not marked. Three rules complete this:

- If most of a flat surface is marked, all of it is. A box that slides along its own plane shows its motion only at the front edge.
- A mark stays while the pose is unknown, for at most 10 s, also when the object fills the view.
- An object that stands still for 3 s becomes part of the room.

The idea follows DynaSLAM (comparison with earlier keyframes) and Dynablox (motion into free space).

**Result.** Error of the longest tracked part, median of 3 runs (boxes: 5):

| Recording | No masks | Person masks | Depth comparison | Both |
|---|---|---|---|---|
| moving_obstructing_box | 0.606 m | 0.247 m | 0.381 m | 0.019 m |
| moving_obstructing_box2 | 0.804 m | 0.636 m | 0.036 m | 0.023 m |
| Nine other indoor recordings | 0.040-1.429 m | 0.016-0.043 m | 0.020-0.358 m | 0.017-0.043 m |

The comparison takes about 4 ms per image.

**Limits.**

- Most of the development used the two box recordings. Tests on unseen recordings with large unknown objects are missing.
- Alone it is not reliable. It fails on 4 of 11 recordings, mostly because people are in view from the first image, or an object enters from a side that was never seen.
- Tracking still stops for 4-6 s while the box hides the room. The two maps were joined afterwards in 9 of 10 runs.
- On `cafe1-2`, a person who passes close to the camera now causes a pause of 0.8 s in 2 of 3 runs.

**Optional restart.** `RGBD.RestartSeconds`, `RGBD.MinStartFeatures` and `RGBD.LinkNewMap` start a new map earlier and near the last known pose. This saves 0.6-1.1 s, and the whole drive stays in roughly one coordinate system if the maps are never joined. It also creates a few more maps, so the options are off in the recommended settings.

**Evidence:** `depth_motion_check_20270102`.

---

# Part 3: Tried without a clear gain

These options exist in the code and are off by default.

| Setting | Finding |
|---|---|
| `ORBmatcher.BorderMargin` | Image-only: helps in 12 of 12 runs. With IMU, 05 and 06 miss the limits. Not committed. |
| `IMU.WindowedBAAccBiasSigma` | Halves the drift on KITTI 01, but 04 becomes worse. |
| `IMU.WindowedBAScaleDrift` | Helps on 08, but makes 10 too small. |
| `IMU.WindowedBAMaxScaleSigma` | Skips corrections whose size is uncertain. With 0.1, nothing changes on six good drives, and 4Seasons `city_loop_1` still breaks: its worst corrections report a small uncertainty (factor 0.17 with 4 %). |
| `IMU.WindowedBARedoShortWindows` | Results of short windows are provisional. Neutral on KITTI 05 on the laptop, worse on the cluster. See "The remaining error on KITTI 05" below. |
| `Initializer.MinViewGap`, with earlier and thinned keyframes before the IMU start | Fixes late starts on `office_loop_1` and KITTI 06, but 3 of 6 runs on KITTI 05 become more than 1 % too large. See "Late starts" below. |
| `IMU.WindowedBA: 2` | Damages older parts of the map. Replaced by mode 3. |
| `IMU.InitGateRefine` | Breaks maps on KITTI 06. |
| `IMU.KeepMapOnEarlyLoss` | The new IMU start on the kept map fails again. |
| `IMU.InitCheckMode` | An earlier check of the first IMU estimate. Only 1 of 6 runs on KITTI 06 was usable. |

## Late starts

**Settings tested together:**

```yaml
Initializer.MinViewGap: 0.2          # seconds between the first two views
IMU.PreInitVisualKeyFrames: 1        # add keyframes when points run low
IMU.PreInitMinKeyFrameInterval: 0.1  # but at least 0.1 s apart
IMU.PreInitThinInterval: 0.25        # thin them just before the IMU start
```

**Problem.** If the first map fails while the car is driving, many restarts follow. On `office_loop_1`, 2 of 4 runs had no lasting map before 106 s.

**Causes.**

1. The first map is often made from two views only 0.03-0.1 s apart, less than 0.7 m of driving. The depths are then poor (inferred from the short distance, not measured), and fewer points fit with every frame.
2. Before the IMU start, upstream adds a keyframe only every 0.25 s. In 106 of 137 failed attempts, the map was lost before the third keyframe.

**Result** (31 December, `start_gap_20261231`):

| Drive | Old start-up | New start-up |
|---|---|---|
| `office_loop_1`, start | 21, 24, 106, 106 s | 21, 21, 24 s |
| KITTI 06, start | 2.3, 7.4 s | 1.5 s in 6 of 6 runs |
| KITTI 06, position error | 1.5, 2.0 m | 1.3-1.7 m, 6 of 6 good |
| `countryside_1`, position error | 27, 36, 41 m | 23, 29, 40 m |
| `neighborhood_1`, position error | 3.3-6.1 m | 3.1-6.5 m |
| KITTI 05, position error | 1.1-1.7 m, 6 of 6 good | 0.8-2.7 m, 3 of 6 good |

**Second comparison** (1 January, `overnight_20270101`): the start-up together with `IMU.WindowedBARedoShortWindows`, against the present settings, three runs each on 11 drives. No drive becomes clearly worse, but the package misses three of the four rules set before the runs: the mean error ratio is 1.02 instead of at most 1, 19 instead of 20 KITTI runs are good, and one start on `office_loop_1` came at 48 s instead of within 30 s. On `neighborhood_1`, all three runs improve (3.9 against 5.7 m).

**Why it is off.** The rule set before the runs asked for no loss of accuracy, and 3 of 6 runs on KITTI 05 miss the size limit of 1 %. The start itself does not explain this: the best run has the largest size error in its first 10 s. In all 12 runs, with either start-up, the position error follows the size of the road at 160-180 s (rank correlation 0.99). With six runs each, the difference between the start-ups can be chance.

**Cause of the spread on KITTI 05.** The windowed BA (2.3) pauses while the car is on road that was mapped before. The first window afterwards is short and measures the size only to about 2 %, but its result stays in the older part of the new road, because later windows update only the newest 50 keyframes (2.4).

With `IMU.WindowedBARedoShortWindows: 1`, later windows update this road again until a full window has measured it. On the laptop (12 runs, `short_window_20270101`):

| | Off | On |
|---|---|---|
| Size error at 160-180 s, spread | 1.14 % | 0.39 % |
| Size error at 160-180 s, mean | +2.2 % | +2.4 % |
| Position error, median (range) | 1.65 m (0.78-2.68) | 1.67 m (1.32-2.04) |
| Median, old / new start-up | 1.43 / 1.94 m | 1.61 / 1.69 m |

The runs become more alike, but a constant error of about 2 % remains. On the cluster, the setting makes this road worse, as the next section shows.

## The remaining error on KITTI 05

**Question.** The road at 160-180 s, just after the car leaves known road, comes out 2-4 % too large in most runs. It sets the position error of the whole drive.

**Cause.**

1. The car drives at nearly constant speed there, so the first full BA windows measure the size poorly. The uncertainty that the BA reports falls from 2.7 to 0.3 % within 25 s. The size error of the windows falls from +4.4 to 0 % in the same time.
2. When the IMU information becomes good, this road has already left the window. It keeps the poor value.
3. The old end of a window comes out larger than the new end (see 2.4). One size factor cannot correct a shape.

It is not explained why these windows err on the large side in every run.

**Ruled out.** None of these removes the error: other IMU noise values, tighter bias limits, free gravity, the image border margin, keypoints aligned to sub-pixel accuracy, a window of 150 keyframes. The reference is right: the stereo cameras alone measure the same road length.

**Consequence for the setting.** `IMU.WindowedBARedoShortWindows` gives the road to the first full window, and that window is a poor one. On the cluster, the size error at 160-180 s rises from +1.8 % (14 runs) to +3.7 % (10 runs), and the median position error from 1.3 to 2.3 m. The setting stays off.

A better rule would trust a window by its reported uncertainty instead of its length. Its values are about three times too small, but they rank the windows correctly. This is not built.

**Evidence:** `kitti05_rest_20270101`.

---

# Part 4: Open problems

## In upstream code

- **Map shrinking at the image border**, see 2.4.
- **Map thrown away at an early stop.** Until a map has 10 s of IMU data, Local Mapping discards it if the camera moves less than 2 cm between keyframes (`src/LocalMapping.cc:173`). On `office_loop_1`, a stop at about 68 s ended maps that had been tracked for up to 11 s. Not changed.
- **Link to a removed keyframe.** After several map resets, a keyframe can still point to a previous keyframe that is no longer in the map. Seen in 1 of 89 runs. It crashed `InertialOptimization()`, whose error message read the missing data; the message is fixed (`3452cd4`), the leftover link is not explained.

## In the project

- `office_loop_1`: after the loop, the car can lose the old road on a straight at about 360 s. The windowed BA then stays paused. Cause unknown. It did not happen in the three runs with the heading weight (2.9), which is too few to be sure.
- Late starts on `office_loop_1` (up to 106 s) and KITTI 06 (up to 10 s). Causes known, the fix is off by default, see "Late starts" in Part 3.
- The pause rule, `KeepOnlyYaw()` and `IMU.WindowedBARedoShortWindows` have no unit tests.

## Known limitation: distorted view through a wet or dirty windscreen

**What happens.** On the 4Seasons drive `city_loop_1` (10.8 km, rain), the map breaks in every run. At 47 s, a wiper stroke leaves a wet film on the left half of the windscreen. It bends the view like a bad lens, also where the image still looks sharp.

1. Points on the left drift away from where the motion of the car puts them, by 1.6-3.4 pixels per second.
2. All of them drift in a similar way, so the camera seems to pitch slowly. The map tips by about 4 degrees between 90 and 130 s.
3. Part of gravity then looks like acceleration along the road. The accelerometer bias, the speed and finally the size of the map become wrong.

**Evidence.** With the left half of the image hidden from 47 s on, the tilt grows by at most 0.6 degrees in six of six runs. With the right half hidden, it grows by 3-6 degrees.

**Why the outlier rejection does not help.** Over 0.2 s, only 7 % of the points in the distorted region miss their place by more than the 2.45 pixels that ORB-SLAM3 allows at the finest image level. The rest pass, pull the estimate with them, and then no longer look wrong.

**What was tried.**

| Attempt | Result |
|---|---|
| Hide only the visibly blurred area | No gain, the displaced points above it stay in |
| Hide the whole left half | Tilt gone, but the position error until 145 s grows from 18-26 m to 34-41 m |
| Let the accelerometer bias change ten times less | No gain |
| Find distorted image regions by comparing them with the gyro | Finds 52 % of them, but also flags up to 7.7 % of the clean view on good drives |

**In the literature.** 12 of 13 systems compared by the authors of One-VIO (arXiv 2612.12068) fail on this drive. Tan et al. (arXiv 2309.05249) also report large errors on it. Published work detects dirt on lenses (SoilingNet, arXiv 1905.01492), removes raindrops from images (Porav et al., arXiv 1901.00893) or models the refraction of a fixed windscreen (Verbiest et al., ECCV 2020). In a short search, no publication was found that describes or solves this chain from a distorted view to a tilted visual-inertial map.

**Scope.** Only the first 150 s were examined. Later breaks on the same drive can have other causes. The project does not try to solve this problem.

---

# Running the tests

```bash
cmake --build build -j4 --target \
  test_bias_prior_edges \
  test_imu_gaps \
  test_orb_pyramid_coordinates \
  test_sim3_rotation \
  test_windowed_inertial_ba \
  test_trajectory_reference \
  test_depth_motion_check

./build/test_bias_prior_edges
./build/test_imu_gaps
./build/test_orb_pyramid_coordinates
./build/test_sim3_rotation
./build/test_windowed_inertial_ba
./build/test_trajectory_reference
./build/test_depth_motion_check
```

All seven passed on 2 January 2027.
