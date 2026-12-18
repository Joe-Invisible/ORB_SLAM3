# Dynamic-object representation and its evolution over time

Status: proposed design, 2026-12-17. Model (G) with RGB-D measurements is
implemented as of 2026-12-18 (section 7.1); the rest is not. This document
fixes the definitions that later object-tracking code and experiments should
share. Open decisions are listed at the end.

Motivation:

- The box-IoU matcher gives identity only by image overlap.
- Feature- and flow-based tracking could make identity more robust.
- Rigid-body pose (as in DynaSLAM II) suits vehicles, but the first test
  sequences contain non-rigid people.

The representation below therefore separates identity, existence and
visibility, geometry, and appearance. Geometry comes at increasing strengths
of assumption.

## 1. Frames, time and notation

| Symbol | Meaning |
|---|---|
| `W_m` | world frame of SLAM map `m`; states from different maps are not comparable |
| `C_k` | camera frame of frame `k`, with timestamp `t_k` (seconds) |
| `T_CkW` | camera pose (`Tcw` in ORB-SLAM3); `T_WCk` is its inverse |
| `π(·)`, `π⁻¹(u, d)` | pinhole projection, and back-projection of pixel `u` at depth `d` |
| `Δt_k = t_k − t_{k−1}` | time between consecutive delivered frames |

Conventions:

- **Time, not frame index.** Motion models use `Δt_k`. Segmentation can drop
  frames (see `ObjectFrameObservation.h`), so the gaps vary.
- **Anchoring.** Object measurements are stored in the camera frame `C_k`,
  together with the frame's reference keyframe. They are expressed in `W`
  only when used.
  - `Tcw` is copied when the frame is tracked, and later bundle adjustment or
    loop closure does not update it.
  - Anchoring lets an object's history be re-expressed after such a correction.
    History stored in world coordinates would keep the old pose errors.
- **Up.** Gravity "up" in `W` is available only in visual-inertial mode, or
  from a known floor plane. Monocular ORB-SLAM3's world frame is the first
  keyframe's camera frame, which is not gravity-aligned.

## 2. Measurement: one instance in one frame

What the pipeline already produces (`ObjectFrameObservation`,
`ObjectInstanceObservation`):

```
z_k^j = (c, s, B, M, F)
F     = { f_i = (u_i, d_i, D_i, p_i) }
```

| Symbol | Meaning |
|---|---|
| `c`, `s` | class and detection score |
| `B`, `M` | box and mask, in input-image pixels |
| `u_i` | keypoint pixel |
| `d_i` | depth: RGB-D only, `-1` otherwise |
| `D_i` | ORB descriptor; not yet copied into `ObjectFeature` |
| `p_i` | matched map point, if any |

The index `j` is local to frame `k`. Identity across frames is assigned by
association (section 5), never by the segmentation.

Derived measurements:

- **RGB-D:** the back-projected mask points `Y = { π⁻¹(u, d) }` in `C_k`,
  summarised by a robust mean and covariance `(ȳ, S)`. Mask boundaries bleed
  into the background depth, so outliers must be rejected.
- **Monocular:** see section 4.

## 3. Object

```
o = (id, ℓ, e, x, A)
```

| Field | Meaning |
|---|---|
| `id` | persistent identity, owned by the track manager |
| `ℓ` | class belief: a distribution over classes, not fixed when the track is created |
| `e = (r, v)` | existence probability `r ∈ [0, 1]` and visibility `v ∈ {visible, partial, occluded, out-of-view}` |
| `x` | geometric and kinematic state (3.1) |
| `A` | appearance: feature tracks `a_i = (u_i, D_i, age, P_i^O)`; the object-frame point `P_i^O` is optional. A global descriptor, such as a colour histogram or a re-identification embedding, can be added. |

### 3.1 Geometric state, from weakest to strongest assumption

**(G) Gaussian / ellipsoid.** For non-rigid objects such as people.

```
x = (μ, μ̇, Σ)
```

- `μ ∈ ℝ³` is the centroid in `W`, `μ̇` its velocity, and `Σ ≻ 0` the object's extent.
- The ellipsoid at `k` sigma is `{ p : (p − μ)ᵀ Σ⁻¹ (p − μ) ≤ k² }`.
- The "pose" of the distribution is `μ` (translation) and `R` from `Σ = R Λ Rᵀ` (orientation).

Caveats:

- **Orientation.** `R` is defined only up to axis order and sign, and is
  undefined when eigenvalues are close. A walking person has two similar
  horizontal axes, so yaw is weak. A gravity-aligned form avoids this but
  needs up:
  ```
  Σ = R_z(ψ) diag(a², b², h²) R_z(ψ)ᵀ
  ```
- **Single views.** One view sees only the front surface. The extent along the
  viewing ray cannot be observed, and `ȳ` is biased toward the camera. A class
  prior (a person is about 0.3 m thick) or several views are needed.
- **Occlusion.** It truncates the visible part and biases `(ȳ, S)`. Partial
  observations should be downweighted or update `μ` only along unoccluded
  directions.

Process and measurement models:

- **Process:** constant velocity, `μ_{k+1} = μ_k + Δt_k μ̇_k + w`, with noise
  scaled by `Δt_k`. `Σ` is a slow random walk on its log axis lengths.
- **Measurement (RGB-D):** `(ȳ, S)` against `(T_CW μ, R_CW Σ R_CWᵀ)`.
- **Measurement (monocular):** the projected dual quadric `C* = P Q* Pᵀ`,
  compared with the mask moments or box (as in QuadricSLAM).

**(R) Rigid body.** As in DynaSLAM II.

```
x = (T_WO, ξ, { P_i^O })
u_i = π(T_CW T_WO P_i^O)
T_WO(k+1) = T_WO(k) · Exp(ξ Δt_k)
```

**(N) Rigid plus deformation.** Joins (G) and (R).

```
P_i(t) = T_WO(t) · (P_i^O + δ_i(t)),   δ_i ~ N(0, σ_i²)
```

- `σ_i → 0` gives (R).
- Dropping point identity and keeping only the first two moments of `{P_i}`
  gives (G).
- Estimating each point's `σ_i` online from its residuals gives a per-part
  rigidity: near-rigid on a person's torso, large on the limbs.

This is the candidate research contribution (see the open decisions).

## 4. Monocular and monocular-inertial specialisation

A single monocular frame gives the bearing of an object, not its range.

- **Range is not observable per frame.** Range along the bearing ray cannot be
  observed, and the ray-direction extent of `Σ` is never observable without a
  prior.
- **Object features don't fix it.** In monocular multi-body reconstruction,
  each independently moving object is recovered only up to its own scale.
  Object features help association and rotation, not range.

### 4.1 State for people on a floor

```
x = (p ∈ ℝ² on the floor plane, v ∈ ℝ², a, h, ψ)
μ = (p, floor_height + h/2)
```

- The yaw `ψ` is optional.
- The person is an upright ellipsoid or cylinder standing on the floor.
- The ray-direction extent comes from the class prior.
- This needs up and a floor height:
  - from visual-inertial SLAM (gravity and metric scale, available after
    inertial initialisation); or
  - from calibration on a robot with a rigidly mounted camera.

### 4.2 Range measurements

The range measurements available without depth are listed below; each is a
measurement term in one filter.

1. **Ground contact.**
   - **Method:** the ray through the mask's lowest pixel, intersected with the
     floor plane.
   - **Needs:** the camera's attitude relative to the floor, the camera height,
     and a visible contact.
   - **Sensitivity:** range error is about `Z² σ_θ / h_cam`, so it is very
     sensitive to attitude at long range.
2. **Size prior.**
   - **Method:** `Z = H / (up · R (r_top − r_bottom))`, with a pinhole special
     case `Z ≈ fy H / pixel height`.
   - **Needs:** the whole body visible and standing.
   - **Insensitive to:** camera attitude, floor and SLAM scale.
3. **Bearing-only with a motion model.** Range becomes observable when the
   camera's motion is not explained by the object's motion model, i.e. the
   camera manoeuvres relative to it (see Qiu et al., T-RO 2019).
   - It is unobservable when the camera is static or only rotates, or moves
     in step with the object.
   - Process noise that admits a person's real accelerations weakens
     observability.
4. **Learned metric depth.** A different sensor model; keep it separate in
   reporting.

Validity checks a monocular system can make itself:

| Cue | Check |
|---|---|
| Ground contact | mask bottom not at the image border |
| Ground contact | implied person height plausible (e.g. 1.0–2.2 m) |
| Size prior | mask touches neither the top nor the bottom border |
| All | detection score above a threshold (0.5 in the experiments) |

### 4.3 Evidence so far (2026-12-17)

Measured against depth images, on sets selected by the checks above. Details
are in `experiment_results/ground_contact_20261217/README.md` and
`experiment_results/size_prior_openloris_20261217/README.md`.

| Sequence | Result |
|---|---|
| TUM fr3/walking_xyz | Neither cue is usable: 82% of detections are cut off at the bottom border; the remaining people are mostly seated or have their legs hidden by the desk. The monocular map has no recoverable floor. |
| OpenLORIS market1-1, 3–6 m | Ground contact with a known mounting floor: 6.6% median error (height-gated). Size prior: 10.8% (14% overall, on 69% of detections). |
| OpenLORIS market1-1, attitude | Monocular SLAM attitude drifts about 6.5°, which biases ground contact by −10% to −16%. Gravity from an IMU, or a calibrated mounting, is needed. |

The size prior and ground contact are complementary: the size prior covers
people whose feet are hidden; ground contact is better when the contact and
floor are known.

## 5. Evolution over time

A track's history is

```
τ_o = { (t_k, x̂_{k|k}, P_{k|k}, a_k) },   a_k ∈ { j, ∅ }
```

where `a_k` is the instance matched in frame `k`, or none. For each delivered
frame:

1. **Predict** `x_{k|k−1}` with `Δt_k`.
2. **Predict visibility.**
   - Project the predicted ellipsoid into `C_k`. Outside the image means **out-of-view**.
   - Depth-order the object against other objects' predictions and the static
     map's depth to get the occluded fraction `ρ`.
3. **Detection probability:**
   ```
   P_D(x, ρ) = P_D⁰ · (1 − ρ) · [in view]
   ```
4. **Associate.** One-to-one assignment, as `ObjectMatcher` enforces. The cost combines:
   - a Mahalanobis gate on the predicted measurement;
   - the share of the object's feature tracks (propagated by optical flow or
     matched by descriptor) that land inside the instance mask;
   - the class likelihood.
5. **Update.** A matched track gets a filter update and its `A` is refreshed.
   An unmatched track gets an existence update:
   ```
   r⁺ = r (1 − P_D) / (1 − r P_D)
   ```
   - A miss while occluded or out of view (`P_D ≈ 0`) leaves `r` unchanged.
     Only a miss when the object should be visible lowers it.
   - This replaces the `misses` counter.
6. **Birth and death.**
   - Birth: an unmatched, sufficiently confident instance starts a track, with
     the initial `r` taken from its score.
   - Death: `r < r_min`, or out of view with position uncertainty too large to
     re-identify.
7. **Re-identification.** When a dormant track (low `r`, large covariance) is
   picked up again, its geometric gate is wide, so appearance should carry
   more weight.

Overlap:

- **Truncated masks.** `InstanceSegmentation` gives overlapping pixels to the
  higher-scoring instance, so a person behind another gets a truncated mask.
- **Merged detections.** A single detection can cover two people, which
  strictly means one measurement from a set of objects.
- **First version.** Keep one-to-one association and let the hidden object
  coast as occluded, with `ρ` from depth ordering.

Optical flow:

- Flow carries the pixel positions in `A` from frame to frame, and helps most
  with partial overlap: boundary flow shows which pixels move with which object.
- Under full occlusion there are no pixels to follow, so identity across the
  gap comes from the motion prediction plus re-identification.
- Survival should be measured separately for each event type: partial
  overlap, full occlusion of a given duration, and leaving and re-entering
  the view.

## 6. Static or dynamic

With `μ̇` estimated, a χ² test of `μ̇ = 0` on `μ̇ᵀ P_μ̇⁻¹ μ̇` can decide whether
an object's points are removed from the static map, instead of class alone.
This addresses the semantic-only limitation in `FYP_CONTEXT.md`: a stationary
person is currently rejected anyway.

A seated person who is gesturing has `μ̇ ≈ 0` but large per-point residuals
`δ_i`, which is an argument for (N).

## 7. Mapping to the current code

| Current | Under this design |
|---|---|
| `ObjectTrack` holds `last`, `hits`, `misses` | Gains `x̂`, `P`, `r`, `v`, `A`, `ℓ`; `misses` becomes derived. |
| `ObjectMatcher` may keep motion state keyed by track id | Motion state moves into the track. Split into an `ObjectStateModel` (predict, update, visibility, `P_D`) and an `ObjectMatcher` (association cost against predictions). The box-IoU matcher stays as one matcher. |
| `ObjectFeature` has no descriptor | Copy the descriptor rows of `Frame::mDescriptors` (32 bytes per keypoint). |
| World-frame poses copied at tracking time | Store measurements anchored to keyframes (section 1). |
| No ground truth for object identity on TUM | Annotate a few sequences, or use proxy measures such as fragmentation and manually reviewed identity switches. |

### 7.1 First implementation: RGB-D, model (G) (2026-12-18)

Selected with `--object-tracking --object-matcher gaussian`; requires RGB-D
input. `--object-matcher box_iou` (the default) is the unchanged baseline.

| Part | Code | Notes |
|---|---|---|
| Observation | `ObjectFrameObservation::depth`, `camera`, `referenceKeyframe` | Depth image (metres) and calibration of the tracked image, filled by `Tracking::RecordSemanticFrame`. |
| Measurement | `DepthMeasurement.{h,cc}` behind `ObjectMeasurementSource` | Section 2's `(ȳ, S)`: eroded mask, depth-mode and MAD outlier rejection, back-projection. Shifted by a half-thickness prior (0.15 m) along the ray. |
| State | `ObjectState.{h,cc}` | Constant-velocity Kalman filter on `[μ, μ̇]` in `W`, a smoothed full `Σ`, visibility and `P_D` from the projected box and the depth image (section 5, steps 1-3). |
| Association | `GaussianMatcher.{h,cc}` | Hungarian on NIS with a χ² gate (99%), then box IoU for pairs without a prediction or measurement. |
| Appearance (optional) | `ColourAppearance.{h,cc}`, `--object-appearance colour` | `A` as a colour histogram per track: hue × saturation of chromatic pixels plus value of achromatic ones, blended on each match. The Bhattacharyya distance vetoes pairs above 0.6 and adds `(d / 0.25)²` to the stage-1 cost. Off by default, so `gaussian` alone stays the geometric-only baseline. |
| Lifetime | `ObjectTrackManager` with a state model | Existence update of section 5 replaces `misses`. Births need score ≥ 0.5 and a valid measurement; deaths when `r < 0.1` or position σ > 1 m. |
| Logs | `object_tracks.csv` (new columns), `object_states.csv` | Every live track per frame, including coasting ones. |

Choices and simplifications of this version:

- **Storage frame** (open decision 1): states are stored in `W` of the map
  active at initialisation. A map change re-initialises the state and keeps
  the identity. The reference keyframe id is recorded for later anchoring.
- **Interface.** The extension point is the measurement source, not a
  state-model interface. A monocular range cue can produce the same
  "centre with covariance in `C_k`" measurement, elongated along the ray,
  for the same filter.
- **Truncation.** A mask cut off by the image border, or by nearer depth
  just outside its edge, gets extra centre noise (0.25 m) along the cut
  image axis and does not update `Σ`. Without this, a person walking
  behind another had its velocity pulled towards zero by the visible
  sliver, and was given a new identity when it came back out.
- **Existence on a match** uses a constant likelihood ratio (`L = 10`),
  `r ← r L / (1 − r + r L)`, capped at 0.999.
- **Colour defaults** (veto 0.6, σ 0.25, model rate 0.1) were set before
  any evaluation, not fitted to a sequence.
- **Not modelled:** camera pose uncertainty, class belief `ℓ`, feature-track
  appearance and flow, and depth ordering against other tracks (occlusion
  comes from the depth image only).

## 8. Open decisions

1. **Storage frame.** Store object history anchored to keyframes, or directly
   in world coordinates?
2. **Up direction.** Where gravity comes from when it is needed: visual-inertial
   SLAM, a calibrated mounting, or a fitted floor plane.
3. **Contribution.** Is (N), rigid plus deformation with per-point rigidity,
   the intended research contribution, or is (G) enough for the project?
4. **Range cues.** Which monocular range cues to implement first. The evidence
   so far favours the size prior plus ground contact where the floor is
   known, before bearing-only range.
5. **Next dataset.** Which dataset to evaluate on next. TUM walking does not
   exercise the monocular range cues; OpenLORIS market does, but has no
   object identity labels.
