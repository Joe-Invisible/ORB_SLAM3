# Do tracked objects stabilise camera tracking when static texture is scarce?

Follow-up note, 2026-12-18. Prompted by the user's recollection that several
papers motivate dynamic-object tracking as a way to keep camera tracking
stable in low-texture scenes. Sources read in full this session (ar5iv / arXiv
HTML): DynaSLAM II, CubeSLAM, AirDOS, VDO-SLAM, and most of arXiv 2610.10564.
Quotes are verbatim. Table numbers were extracted from HTML; check against
the PDFs before citing them in the thesis.

## Takeaway

The claim is made explicitly by DynaSLAM II, CubeSLAM and AirDOS. In these
papers "low texture" mostly means *static features are scarce or occluded
by movers*, not a textureless room. The supporting evidence is narrower than
the claim:

- CubeSLAM has the clearest monocular result. Against a feature-masking
  baseline on KITTI raw, it cuts mean translation error from 4.96 m to 3.42 m.
- AirDOS gains strongly on a crowd-filled synthetic scene but not on KITTI.
  In its controlled ablation the gain over static-only BA is about 0.5%.
- DynaSLAM II's own tables show plain masking (DynaSLAM) slightly ahead on
  average.
- VDO-SLAM argues the reverse direction: camera accuracy drives object
  accuracy.

No controlled study was found that varies static texture and compares
"remove movers" against "track and use movers". The one controlled
texture-scarcity study (2026) tests removal only. It finds that removal
reduces tracking completeness at the lowest texture level. That supports
the premise (removal costs constraints) but not the remedy.

## Cited findings

### DynaSLAM II (Bescos et al., RA-L 2021) — https://ar5iv.labs.arxiv.org/html/2010.07820

Claims:

- Abstract: tracking objects "is also beneficial for camera tracking".
- Sec. IV-A: objects "provide the BA with rich clues for camera pose
  estimation when the static representation is not sufficient".
- Sec. IV-A: this happens when "dynamic objects occlude nearby scene regions
  and thus static features only provide valuable hints for accurately
  estimating the camera rotation".
- On masking (KITTI seq 0001, parked cars), the features of "the static
  vehicles" are "not utilized", so "DynaSLAM shows a larger trajectory
  error".
- Limitation (Conclusions): the feature-based design "limits its ability ...
  to track objects with low texture". The objects themselves need texture.

Evidence, mean ATE in m:

| Benchmark | ORB-SLAM2 | DynaSLAM (masking) | DynaSLAM II | Other |
|---|---|---|---|---|
| KITTI tracking (Table I) | 2.33 | 1.45 | 1.54 | — |
| KITTI raw (Table II) | 3.73 | 1.30 | 1.44 | ClusterVO 1.53 |

The paper has no ablation of joint BA against masking.

### CubeSLAM (Yang & Scherer, T-RO 2019) — https://ar5iv.labs.arxiv.org/html/1806.00557

Claims:

- Abstract: "Objects can provide long-range geometric and scale constraints
  to improve camera pose estimation and reduce monocular drift."
- Introduction: "A method to utilize moving objects to improve pose
  estimation in dynamic scenarios."
- Sec. II-C: feature-only approaches "are likely to fail in highly dynamic
  environments due to the lack of reliable static background features".
- Sec. VI-B: "our algorithm can still estimate camera poses using only the
  object-camera measurement".

Low texture (TUM fr3_cabinet, static object):

- "existing monocular SLAM algorithms all fail on it due to few point
  features".
- CubeSLAM reaches "absolute camera pose error ... 0.17m".
- Counter-evidence in the same section: on ICL room2 it is "sacrificing
  some camera pose accuracy due to imperfect object measurements". Pose
  error there: CubeSLAM 0.03, DSO 0.01, ORB 0.02.

Dynamic objects (KITTI raw, monocular, Table V). The baseline removes
features inside dynamic object regions.

| | Mean translation error (m) |
|---|---|
| ORB, masking, no loop closure | 4.96 |
| CubeSLAM | 3.42 |

- Per sequence, masking vs CubeSLAM: 2.34/0.99, 11.5/7.62, 2.4/1.94,
  2.31/1.50, 8.45/5.39, 2.76/3.07. CubeSLAM is worse only on the last.
- The paper's caveat: "in the last two sequences, objects are usually
  observed by only a few frames".

### AirDOS (Qiu et al., ICRA 2022) — https://ar5iv.labs.arxiv.org/html/2109.09903

Claims:

- Abstract: "camera pose estimation can be improved by incorporating dynamic
  articulated objects".
- Sec. III-C: "when the static features are not reliable enough, moving
  objects can correct the camera pose estimation".
- Conclusion: "especially when there is an aggressive rotation or static
  features are not enough to support the visual odometry".

Evidence: TartanAir Shibuya, a synthetic crowd. Overall ATE in m:

| | AirDOS | ORB-SLAM | VDO-SLAM |
|---|---|---|---|
| With masks | 0.1449 | 0.3044 | 0.3717 |
| Without masks | 0.8379 | 1.0226 | — |

- The paper's with-mask percentages do not reproduce from its Overall row.
- On KITTI tracking it reports no gain: objects "are relatively far and
  small, and there are plentiful static features".
- Simulated ablation, with a 1:1.8 static-to-dynamic landmark ratio: ATE
  23.351 cm with static points only, 23.227 cm with full object BA. That
  is about 0.5%.
- The human model is articulated (skeleton keypoints with segment-rigidity
  factors), not a centroid.

### VDO-SLAM (Zhang et al., 2020) — https://ar5iv.labs.arxiv.org/html/2005.11052

- It says SLAM and multi-object tracking are "mutually beneficial", without
  a camera-pose experiment behind it.
- Its stated direction is the reverse: "The camera pose estimation has a big
  influence on the accuracy of the object motion estimation."
- Its joint optical-flow refinement improves camera error by about 10%
  (0.0987 → 0.0866 m). That refines flow; it does not feed object motion
  back into the camera pose.

### Controlled texture-scarcity study (Xue, arXiv 2610.10564, Oct 2026; submitted to IROS) — https://arxiv.org/abs/2610.10564

Setup:

- Synthetic rooms, with static texture reduced in four levels (L0–L3).
  Mean FAST corners per level: 326, 151, 39, 29.
- 0, 1 or 3 walking (rigid) mannequins.
- Compared: ORB-SLAM2 with no filter, a flow/epipolar removal filter, and a
  DynaSLAM-style geometric removal filter.
- Stereo and RGB-D; 720 runs.
- It does **not** test tracking or using dynamic objects.

Findings, from the abstract:

- Filtering helped "mainly in the most dynamic cells".
- The benefit "did not decline monotonically with texture".
- At the lowest texture level, filtering "reduced tracking completeness".
- ORB-SLAM2 never initialised in static L3 scenes.

Notable cells (median ATE cm / completeness % / failed runs):

| Cell | None | Geom |
|---|---|---|
| RGB-D, L2, three agents | 87.9 / 100 / 2 | 47.4 / 68 / 6 |

Statistics: only one cell is significant after Holm correction (Geom,
RGB-D, L0 with three agents).

It cites related low-texture remedies that add constraints by other means:

- line features: IL-SLAM;
- density-adaptive thresholds: SFSE-SLAM;
- falling back to direct refinement: SR-SLAM.

These do not use object tracking.

Not fully read: the second third of the HTML (discussion and conclusion).

## Inferences (mine)

- Where tracked movers help in these papers, the mechanism is a rigid-body
  constraint. Points on a car, or limb segments for AirDOS, move under one
  shared transform, which ties the camera pose down.
- A person tracked as a centroid with a constant-velocity prior gives a
  much weaker constraint. It is one 3D point per person, from RGB-D or a
  floor-contact range, whose motion is itself uncertain. Feeding it into
  ORB-SLAM3's camera optimisation would add little. It could also bias the
  camera when the person accelerates against the prior.
- The defensible use in this project is the one the main report already
  recommends: use person tracks to reject features. Any "objects stabilise
  the camera" experiment would need a rigid or articulated model.
- A low-cost test of the premise on our own data: on TUM walking and
  OpenLORIS, log static-feature count per frame after person masking.
  Correlate it with tracking loss and with local ATE. That shows whether
  scarce static features after masking are actually a failure cause here.

## Gaps

- I found no study that varies static texture and compares removal against
  object-aware camera estimation.
- ClusterVO and TwistSLAM may make similar claims (TwistSLAM constrains the
  camera with object mechanical links); I did not re-read them for this note.
- DL-SLOT (LiDAR, arXiv 2202.11431) says object tracking adds constraints to
  the SLAM optimisation, but I did not read it in full.
