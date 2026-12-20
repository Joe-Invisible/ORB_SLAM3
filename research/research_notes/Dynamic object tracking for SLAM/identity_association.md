# Object identity preservation: data association and re-identification in dynamic SLAM and online MOT

Notes compiled 2026-12-18. Provenance markers used below:
- **[verified]**: the claim was read from the cited page during this research session.
- **[recalled]**: the claim restates the cited paper's abstract or method from prior knowledge; the URL is the paper itself, but the page was not re-opened in this session. Spot-check these before quoting numbers in a report.
- Inferences are kept in the "Inferences" subsections and are my own reasoning.

---

## 1. Tracking-by-detection association: cues and cost terms

### Takeaway
The SORT family evolved from a single IoU cost over a Kalman prediction (SORT, 2016) to fused costs: Mahalanobis gating plus appearance embeddings (DeepSORT, 2017), use of low-score detections (ByteTrack, 2021/22), observation-centric motion terms (OC-SORT, 2022/23), camera-motion compensation plus gated IoU–ReID fusion (BoT-SORT, StrongSORT, Deep OC-SORT), and weak cues such as confidence and height (Hybrid-SORT, 2023/24). Successors from 2024 to 2026 move association onto the ground plane or into 3D (UCMCTrack), or learn it (MOTIP, CAMELTrack, TrackTrack). The 3D trackers (AB3DMOT, SimpleTrack) use 3D IoU or GIoU and centroid distance from a 3D Kalman state.

### Cited Findings
**Classical image-plane trackers**
- **SORT (2016)**: Kalman filter with constant image-plane velocity on box centre, scale and aspect ratio. Hungarian assignment on IoU between predicted and detected boxes, with a minimum-IoU threshold. Appearance is not used. The paper reports 260 Hz, "over 20x faster" than the trackers it compared against [recalled] — [Bewley et al., arXiv:1602.00763](https://arxiv.org/abs/1602.00763)
- **DeepSORT (2017)**: adds (a) Mahalanobis distance between the Kalman-predicted state and the detection, used as a chi-square gate (95% quantile), and (b) the smallest cosine distance between a 128-d CNN re-ID embedding and a per-track gallery of recent embeddings (budget of about 100). The cost is a weighted sum, and assignment is only admissible inside both gates. The abstract reports identity switches reduced by 45% [recalled] — [Wojke et al., arXiv:1703.07402](https://arxiv.org/abs/1703.07402)
- **ByteTrack (2021, ECCV 2022)**: associates *every* detection box. High-score boxes are matched first. Low-score boxes (often occluded objects) are then matched to the remaining tracks by IoU, which "recovers true objects and filters out background." The paper reports 80.3 MOTA, 77.3 IDF1 and 63.1 HOTA on the MOT17 test set at 30 FPS on a V100 [recalled] — [Zhang et al., arXiv:2110.06864](https://arxiv.org/abs/2110.06864)
- **OC-SORT (CVPR 2023)**: uses the detector *observations* to fix the Kalman filter's error build-up during occlusion. It has three parts. **ORU** (Observation-centric Re-Update): when a lost track is re-associated, it builds a virtual trajectory between the last and the new observation and re-runs the filter along it. **OCM** (Observation-Centric Momentum): adds a direction-consistency cost term computed from observations. **OCR** (Observation-Centric Recovery): runs a second association between unmatched tracks' *last observations* and the remaining detections. The paper claims 700+ FPS on a single CPU, motion-only [recalled] — [Cao et al., arXiv:2203.14360](https://arxiv.org/abs/2203.14360)
- **BoT-SORT (2022)**: (1) Kalman state uses box width and height directly rather than aspect ratio. (2) Camera-motion compensation (CMC): global affine motion is estimated from sparse optical-flow keypoints with RANSAC, then applied to the track predictions. (3) IoU–ReID fusion: an appearance distance only counts when the IoU distance and the appearance distance both pass gates, and the minimum of the two is used. The paper reports 80.5 MOTA, 80.2 IDF1 and 65.0 HOTA on MOT17 [recalled] — [Aharon et al., arXiv:2206.14651](https://arxiv.org/abs/2206.14651)
- **StrongSORT (2022, IEEE TMM 2023)**: upgrades DeepSORT with a stronger re-ID backbone, ECC camera compensation, an NSA Kalman filter (measurement noise scaled by detection confidence), and EMA-updated appearance features. It drops the matching cascade in favour of a single global match. It adds two offline post-processors: **AFLink**, which links tracklets on spatio-temporal cues alone, and **GSI**, Gaussian-smoothed interpolation over gaps [recalled] — [Du et al., arXiv:2202.13514](https://arxiv.org/abs/2202.13514)
- **Deep OC-SORT (2023)**: adds Camera Motion Compensation, Dynamic Appearance and Adaptive Weighting to OC-SORT. Dynamic Appearance changes the EMA rate of the appearance feature with detection confidence, so low-confidence or occluded crops barely change the stored embedding. Adaptive Weighting raises the weight of appearance when one track–detection pair is clearly more distinctive than its alternatives. It reports 61.3 HOTA on DanceTrack [verified] — [Maggiolino et al., arXiv:2302.11813](https://arxiv.org/abs/2302.11813v1); [ar5iv HTML](https://ar5iv.labs.arxiv.org/html/2302.11813)
  - In the CMU students' preliminary experiments, basic ReID models *reduced* OC-SORT performance on MOT17/20 [verified] — [CMU MSCV project page](https://mscvprojects.ri.cmu.edu/2022team14/experiments/)
- **Hybrid-SORT (AAAI 2024)**: adds "weak cues" to OC-SORT's strong spatial and motion cues. These are a *confidence state* and a *height state*, both modelled in the Kalman filter. The authors argue that strong cues become unreliable under occlusion and clustering. The method is plug-and-play and training-free, and a ReID variant adds cosine appearance distance [verified] — [Yang et al., arXiv:2308.00783](https://arxiv.org/html/2308.00783v2); [HF summary](https://huggingface.co/papers/2308.00783.md)
  - **OA-SORT (2026)** builds occlusion-aware modules on Hybrid-SORT and reports 63.1 HOTA on DanceTrack. Adding these modules to several trackers improved HOTA by 2.08% on average [verified] — [arXiv:2603.06034](https://arxiv.org/pdf/2603.06034)

**2024–2026 successors**
- **UCMCTrack (AAAI 2024)**: a motion-only tracker. Boxes are mapped to the **ground plane** through a homography, and a constant-velocity Kalman filter runs on the ground plane. Camera-motion errors are absorbed into process noise ("Process Noise Compensation"), and one set of compensation parameters serves the whole sequence instead of per-frame CMC. The association cost is a **Mapped Mahalanobis Distance (MMD)**, used in place of IoU because IoU fails when boxes stop overlapping (fast motion, low frame rate, camera motion). Assignment is Hungarian. A benchmark listing gives MOT17 HOTA 65.8 and KITTI test HOTA 77.1 [verified] — [Yi et al., arXiv:2312.08952](https://arxiv.org/html/2312.08952v2); [GitHub](https://github.com/corfyi/UCMCTrack); [PwC mirror](https://astro.paperswithcode.com/paper/ucmctrack-multi-object-tracking-with-uniform)
- **TrackTrack (CVPR 2025, "Focusing on Tracks")**: argues that global optimisation and multi-stage cascades ignore the specific nature of MOT assignment. It replaces them with **Track-Perspective-Based Association (TPA)**, a joint single-stage association, and **Track-Aware Initialization (TAI)**. Evaluated on MOT17, MOT20 and DanceTrack. The supplement shows TPA beating a multi-stage strategy on most metrics, and its failure cases include a track being taken over by another after detection noise [verified] — [CVPR 2025 poster](https://cvpr.thecvf.com/virtual/2025/poster/35174); [supplement](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Shim_Focusing_on_Tracks_CVPR_2025_supplemental.pdf); code at github.com/kamkyu94/TrackTrack
- **MOTIP (2024; CVPR 2025)**: treats association as **in-context ID prediction**, learned end to end with no hand-crafted rules. It reports 67.5 HOTA and 57.6 AssA on the DanceTrack test set [verified] — [Gao et al., arXiv:2403.16848](https://arxiv.org/html/2403.16848v2)
- **CAMELTrack (2025)**: keeps tracking-by-detection but replaces SORT heuristics with a learned multi-cue association module (CAMEL). It reports 13 FPS and less than an hour of association-centric training on one GPU. One variant uses pose keypoints [verified] — [Somers et al., arXiv:2505.01257](https://arxiv.org/html/2505.01257v1)
  - A 2026 paper reports that CAMELTrack's SportsMOT test gain comes with *more* identity switches, and that keypoint-enabled checkpoints show *lower* HOTA, AssA and IDF1 on validation [verified via search snippet, not opened] — [IJACSA paper](https://thesai.org/Downloads/Volume17No11/Paper_12-Online_Multi_Object_Tracking_Via_Recent_Observation.pdf)
- **"Beyond the Image Plane: World-Grounded Queries for MOT" (2026)** appeared in search results. It suggests a trend toward associating in world coordinates, but I did not open it — [arXiv:2609.00924](https://arxiv.org/pdf/2609.00924)

**3D trackers (LiDAR/stereo/RGB-D-style states)**
- **AB3DMOT (IROS 2020)**: 3D Kalman filter (position, yaw, size, velocity), 3D IoU cost, Hungarian assignment. It introduced the AMOTA/AMOTP and sAMOTA metrics (integrated over recall thresholds) and reports 207.4 FPS on KITTI [recalled] — [Weng et al., arXiv:2008.08063](https://arxiv.org/abs/2008.08063)
- **SimpleTrack (2021)**: breaks 3D MOT into pre-processing (NMS on detections), motion model, association, and life-cycle management. It recommends **GIoU** (or centroid distance) over plain 3D IoU, because GIoU still gives a useful cost when boxes do not overlap. It also uses two-stage association (a second pass with relaxed or low-score detections to keep tracks alive) and separates "output" from "prediction" boxes [recalled] — [Pang et al., arXiv:2111.09621](https://arxiv.org/abs/2111.09621)

**Learned class-agnostic association cues**
- **MASA (CVPR 2024 Highlight)**: learns instance-level matching from *unlabelled static images*. SAM's dense region proposals serve as pseudo-instances, and augmented pairs act as the "tracks". A MASA adapter plugs into frozen detectors and segmenters (SAM, Detic, Grounding-DINO), adding a tracking embedding without retraining the backbone. On open-vocabulary MOT (TAO-based), MASA-GroundingDINO reports TETA of 47.3 (base) and 41.9 (novel), against 35.5 base TETA for OVTrack. The paper claims zero-shot association better than in-domain supervised methods [verified] — [Li et al., arXiv:2406.04221](https://arxiv.org/abs/2406.04221); [GitHub README](https://github.com/siyuanliii/masa)

### Inferences
- The cues fall into three groups. **Geometric** cues are IoU, GIoU, centroid distance and MMD. **Probabilistic motion** cues are Mahalanobis gating on a Kalman prediction, OC-SORT's direction consistency, and Hybrid-SORT's confidence and height. **Appearance** cues are re-ID embeddings, colour histograms and MASA embeddings. Every strong tracker uses a cheap geometric or motion gate first and lets appearance decide only inside that gate (DeepSORT's admissibility gates, BoT-SORT's IoU–ReID gate). That gating design addresses the "wrong re-match" failure directly. An appearance-only match, such as a colour-histogram re-ID with no motion or 3D gate, is the configuration these papers avoid.
- In a SLAM system the "motion gate" can be much stronger than in 2D MOT. The camera pose is known, so a 3D track state can be projected into the current image with the actual ego-motion, which amounts to UCMCTrack's ground-plane idea with a real pose instead of an estimated homography. A metric Mahalanobis distance in 3D (or on the floor plane), together with depth from RGB-D, separates people who overlap in 2D but sit at different depths.
- Colour histograms are weak re-ID features for people because clothing colours repeat and lighting changes. Learned person re-ID embeddings (the OSNet or FastReID class used by BoT-SORT and StrongSORT) or class-agnostic MASA embeddings are the published alternatives. Their GPU cost must be weighed against the 320x320 YOLO budget.

### Gaps
- I did not find independent, like-for-like comparisons of the *cost terms alone* (for example IoU vs GIoU vs MMD vs 3D Mahalanobis) on indoor, handheld-camera data similar to TUM RGB-D or OpenLORIS. Published ablations are on MOT17, MOT20, DanceTrack and KITTI.
- BoostTrack and BoostTrack++ (2024), DiffMOT (CVPR 2024), SparseTrack and other 2024 variants were not covered by my searches, so no verified claims are given for them.

---

## 2. Assignment methods and track lifecycle management

### Takeaway
Online trackers mostly use the Hungarian algorithm on a gated cost matrix, often in **cascades**: DeepSORT's age-ordered cascade, ByteTrack's high-then-low score passes, OC-SORT's last-observation recovery pass. Greedy matching appears in some 3D trackers. TrackTrack (2025) argues for a single joint stage, and MOTIP and CAMELTrack learn the assignment. The lifecycle pattern is the same across the field: tentative birth (N consecutive hits), confirmed tracks, coasting on prediction while unmatched, deletion after max_age, plus offline or online re-linking (AFLink, GSI).

### Cited Findings
- **SORT**: Hungarian on IoU. Unmatched detections start new tracks, and tracks are deleted after a short number of unmatched frames. The authors justify this by noting that the constant-velocity model predicts poorly over long gaps, and they leave re-ID to future work [recalled] — [arXiv:1602.00763](https://arxiv.org/abs/1602.00763)
- **DeepSORT**: new tracks are *tentative* for their first 3 frames and deleted if unmatched in that window. Confirmed tracks are deleted after A_max frames (30 in the paper) without a match. A **matching cascade** gives priority to tracks seen more recently, so that long-coasting tracks with inflated covariance do not steal detections. A final IoU pass handles tentative and age-1 tracks [recalled] — [arXiv:1703.07402](https://arxiv.org/abs/1703.07402)
- **ByteTrack**: two-stage association. Stage 1 matches high-score detections to all tracks (IoU, or IoU with ReID). Stage 2 matches low-score detections to the still-unmatched tracks by IoU only. Unmatched low-score boxes are discarded, and tracks are born only from high-score unmatched boxes. Lost tracks are kept for a buffer of frames (30 by default) so they can be re-activated [recalled] — [arXiv:2110.06864](https://arxiv.org/abs/2110.06864)
- **OC-SORT**: OCR adds a recovery association between unmatched tracks' last observed boxes and leftover detections. When a lost track is re-found, ORU re-integrates the virtual trajectory to undo the drift of coasting [recalled] — [arXiv:2203.14360](https://arxiv.org/abs/2203.14360)
- **StrongSORT**: replaced DeepSORT's matching cascade with a plain global linear assignment, because the cascade became a limitation once the tracker components were stronger. **AFLink** (global tracklet linking without appearance) and **GSI** (interpolation over missed detections) act as offline post-processing [recalled] — [arXiv:2202.13514](https://arxiv.org/abs/2202.13514)
- **TrackTrack (CVPR 2025)**: argues that multi-stage cascades and global optimisation both ignore MOT-specific assignment structure, and proposes Track-Perspective-Based Association (a single joint stage). **Track-Aware Initialization** controls track birth so that new tracks do not spawn on duplicate or noisy boxes [verified] — [CVPR poster](https://cvpr.thecvf.com/virtual/2025/poster/35174); [supplement](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Shim_Focusing_on_Tracks_CVPR_2025_supplemental.pdf)
- **SimpleTrack (3D)**: identifies life-cycle management as a main source of errors. Its two-stage association keeps tracks alive on lower-score detections instead of killing them early [recalled] — [arXiv:2111.09621](https://arxiv.org/abs/2111.09621)
- **AB3DMOT**: Hungarian on 3D IoU, with tracks born after a minimum number of hits and deleted after a maximum number of misses [recalled] — [arXiv:2008.08063](https://arxiv.org/abs/2008.08063)
- **Learned association (MOTIP, CAMELTrack)**: MOTIP predicts the ID label of each detection from an in-context track history. CAMELTrack learns a multi-cue association module but stays inside a tracking-by-detection loop [verified] — [arXiv:2403.16848](https://arxiv.org/html/2403.16848v2); [arXiv:2505.01257](https://arxiv.org/html/2505.01257v1)

### Inferences
- An identity switch at the image border is consistent with a lifecycle that deletes the track or lets it coast badly at exit, then gives a new (or wrong) ID at re-entry. Published remedies are (a) a "lost" buffer with re-activation (ByteTrack, DeepSORT max_age), (b) a recovery pass that matches lost tracks' *last observation* rather than a drifted prediction (OC-SORT OCR), and (c) appearance confirmation before re-activation. In SLAM, a further option is to project the 3D track into the current image. A track predicted *outside* the frustum is "out of view" rather than "lost", so it should not compete for detections until its predicted position returns into view. That is an inference from SLAM geometry and not a published MOT rule.
- Tentative-track confirmation (DeepSORT's 3 frames, TrackTrack's TAI) is the standard fix for spurious births caused by fragmented masks and one-frame false positives.

### Gaps
- I found no paper that states lifecycle parameters (max_age, n_init) tuned for SLAM frame rates or for asynchronous detection at a lower rate than tracking, which is the case when YOLO runs off the tracking thread.
- No network-flow or batch method was verified here for online use. They are generally offline and were not prioritised.

---

## 3. How dynamic SLAM systems associate objects

### Takeaway
SLAM systems mostly associate objects through **shared geometry rather than boxes**. DynaSLAM II and CubeSLAM match keypoints against each object's map points. VDO-SLAM and DynoSAM propagate per-point labels with dense optical flow or mask tracking. Mask-based dense RGB-D systems (MaskFusion, MID-Fusion) project the object model into the frame and compare it with new masks. Ego-motion enters by estimating camera pose from static points first and then predicting object poses with a constant-velocity model. Re-identification after long occlusion or leaving the view is largely unaddressed: VDO-SLAM explicitly assigns a *new* label to objects that enter at the border or reappear after occlusion.

### Cited Findings
- **DynaSLAM II (RA-L 2021)**, stereo/RGB-D on ORB-SLAM2 [verified, from ar5iv HTML]:
  - Static features are matched first to estimate the camera pose. Dynamic features are then matched to *object map points* in the local map, (a) by reprojection under an inter-frame constant-velocity model when the object velocity is known, or (b) by brute-force matching restricted to the most-overlapping instance in consecutive frames when (a) fails.
  - "Our framework handles occlusions since current key points are matched to map objects" instead of only previous-frame objects.
  - Track IDs: "If most of the key points assigned to a new object are matched with points belonging to one map object, the two objects are attributed the same track id." This runs in parallel with an instance-to-instance match on the IoU of the CNN 2D boxes.
  - Objects are only created for dynamic classes (vehicles, pedestrians, animals). The first pose sits at the centroid of the object's 3D points, and the object's bounding box is fitted once per track and refined after at least 3 keyframes.
  - There is no explicit termination or re-ID policy, and the system misses distant objects that have too few stereo features.
  - Runtime: tracking thread 80.10 ms (KITTI 0003, ≤2 objects) and 94.56 ms (0020, up to 20 objects), so about 10–12 fps *excluding segmentation CNN time*. The authors call it "the only system that can provide at present a real-time solution" among those they compared.
  - Metrics: KITTI MOTP in BEV and 3D by difficulty (64.69/58.75/58.36 BEV, 53.14/48.66/48.57 3D), and per-object ATE/RPE, because "MOTP alone ignores trajectory quality."
  — [Bescos et al., arXiv:2010.07820](https://ar5iv.labs.arxiv.org/html/2010.07820)
- **VDO-SLAM (2020)**, RGB-D/stereo [verified, ar5iv HTML]:
  - Uses Mask R-CNN instance masks and PWC-Net dense optical flow, sampling every third pixel within masks to obtain many object points.
  - **Label association by flow voting:** each point takes the label that occurs most often among its correspondences in the previous frame.
  - An object that starts moving, **enters at the image boundary, or reappears after occlusion gets a new tracking label**.
  - When segmentation fails, previously tracked object points are propagated to recover the mask. In one example the mask failed on 33 of 80 frames, yet tracking continued with a mean speed error of 2.64 km/h.
  - A point is dynamic if its scene-flow magnitude exceeds 0.12, and an object is dynamic if more than 30% of its points are.
  - Tracking runs at 5–8 fps on an i7 laptop CPU, *with segmentation and flow computed offline*.
  - Metrics: object pose-change error E = T̂⁻¹T (translation in metres, rotation in degrees), RMSE over time and objects, and speed error.
  — [Zhang et al., arXiv:2005.11052](https://ar5iv.labs.arxiv.org/html/2005.11052)
- **DynoSAM (2025; T-RO special issue, v3 Nov 2025)**, open-source GTSAM-based framework [verified]:
  - The front end uses YOLOv8 instance segmentation and RAFT dense flow. "Before tracking dynamic keypoints, object masks are tracked," and per-frame instance labels are remapped to temporally consistent object labels. Users can supply their own segmentation.
  - Keypoints are sampled densely in each tracked mask and propagated by flow, and only previous-frame inliers are reused.
  - Moving objects are identified by scene flow. Each object is tracked in its own thread.
  - The paper does not assess re-association after occlusion.
  - Object motion error is reported as SE(3) RMSE (translation and rotation) on KITTI tracking, the simulated Outdoor Cluster set and OMD. The paper proposes a frame-agnostic object motion metric.
  — [Morris et al., arXiv:2501.11893](https://arxiv.org/html/2501.11893v3); [code](https://github.com/ACFR-RPG/DynOSAM)
  - Follow-up "Online Dynamic SLAM with Incremental Smoothing and Mapping" (2025) uses iSAM2 with a hybrid object-centric and world-centric parameterisation for sparsity, which makes the back end online [verified, search snippet] — [arXiv:2509.08197](https://arxiv.org/html/2509.08197v1)
  - "The Importance of Coordinate Frames in Dynamic SLAM" (2023) by the same group discusses the object-motion parameterisation [title only] — [arXiv:2312.04031](https://arxiv.org/pdf/2312.04031)
- **CubeSLAM (2019, T-RO)**: monocular object SLAM with 3D cuboids. Object association across frames relies on feature points that belong to the object, and dynamic objects get a motion model [recalled] — [Yang & Scherer, arXiv:1806.00557](https://arxiv.org/abs/1806.00557)
- **MaskFusion (ISMAR 2018)** and **MID-Fusion (ICRA 2019)**: object-level RGB-D fusion. Each object model is rendered or projected into the current frame and compared by overlap with the incoming instance masks. Mask R-CNN runs asynchronously at a lower rate than tracking in MaskFusion [recalled] — [MaskFusion, arXiv:1804.09194](https://arxiv.org/abs/1804.09194); [MID-Fusion, arXiv:1812.07976](https://arxiv.org/abs/1812.07976)
- **ClusterVO (CVPR 2020)**: clusters landmarks into rigid bodies without class-specific models, using a probabilistic (CRF-style) assignment of points to clusters over frames, with semantic boxes as one cue [recalled] — [Huang et al., arXiv:2003.12980](https://arxiv.org/abs/2003.12980)
- **TwistSLAM (2022)**: panoptic segmentation splits the map into "stuff" and "things"; dynamic things are tracked as clusters with mechanical constraints on their motion [recalled] — [Gonzalez et al., arXiv:2202.12384](https://arxiv.org/abs/2202.12384)
- **BA-Track ("Back on Track", ICCV 2025)**: couples bundle adjustment with a learned 3D point tracker, built on CoTracker, that separates camera-induced motion from object motion. It is aimed at dynamic reconstruction, not object identity [verified, search snippet] — [arXiv:2504.14516](https://arxiv.org/pdf/2504.14516); [ICCV supplement](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Chen_Back_on_Track_ICCV_2025_supplemental.pdf)
- **CAD-SLAM (2025)**: finds dynamic regions by comparing map renderings with new observations and runs bidirectional tracking over the sequence [verified, search snippet] — [arXiv:2505.19420](https://arxiv.org/html/2505.19420v2)

### Inferences
- The SLAM-native identity cue is **map-point sharing**: the fraction of current keypoints that match one object's map points (DynaSLAM II's majority vote). It is robust to box jitter and partial occlusion, because matching is against the accumulated object map and not the last frame. For **non-rigid people** it degrades: ORB descriptors on clothing change as limbs move, and DynaSLAM II's model is rigid. Short-baseline point tracks (optical flow or KLT inside masks, as in VDO-SLAM and DynoSAM) are more tolerant of deformation from frame to frame, but they cannot re-identify an object after it leaves the view.
- No surveyed SLAM system ships a re-ID stage for objects that leave and re-enter the view. VDO-SLAM explicitly creates a new label. A SLAM project would therefore borrow lost-track buffers and appearance re-activation from MOT (Section 2) and add the 3D/frustum gate described there.
- All the dynamic-SLAM runtimes found here (DynaSLAM II 10–12 fps, VDO-SLAM 5–8 fps) *exclude* segmentation and flow. End-to-end real-time claims therefore need separate verification.

### Gaps
- **MOTSLAM** (Zhang et al., IROS 2022, monocular, uses an off-the-shelf MOTS tracker for identity): no URL was verified in this session, so its details are not cited.
- I did not verify the runtimes or exact association thresholds for MaskFusion, MID-Fusion, ClusterVO, TwistSLAM or CubeSLAM.
- DynoSAM's computation-time section was truncated in the fetch, so no FPS figure is given.

---

## 4. Class-agnostic and open-world tracking (TAO, OWTB, segment-and-track, point trackers)

### Takeaway
Open-world tracking benchmarks (TAO, TAO-OW with the OWTA metric, open-vocabulary MOT with TETA) show that unknown-class association remains clearly harder than known-class association: about 39–47 OWTA unknown vs about 60 known. The strongest class-agnostic identity sources are (a) learned universal matching embeddings (MASA, 2024), which can be bolted onto any detector or segmenter, and (b) SAM2-family memory-based mask propagation (SAM2, SAMURAI, SAM-MT, SAM1K, and DEVA/XMem/Cutie before them). The cost of (b) grows with the number of objects unless the newer multi-target variants are used. Point trackers (CoTracker, TAPIR, BootsTAP) give dense correspondences that can carry a mask identity forward. In SLAM they have been used for motion separation (BA-Track), not object re-ID.

### Cited Findings
- **TAO-OW / OWTB (CVPR 2022 Oral)**: classes are split into known (with training data) and unknown. The **OWTA** metric combines detection *recall*, which ignores false positives because annotations are incomplete, with association accuracy, and is reported separately for known and unknown classes. The paper's central finding is that tracking unknown objects is clearly harder [verified] — [Liu et al., arXiv:2104.11221](https://arxiv.org/abs/2104.11221v2); [CVF PDF](https://openaccess.thecvf.com/content/CVPR2022/papers/Liu_Opening_Up_Open_World_Tracking_CVPR_2022_paper.pdf)
  - Validation numbers: OWTB 60.2 OWTA known and 39.2 unknown; Video OWL-ViT 56.6 known and 47.3 unknown — [Video OWL-ViT, arXiv:2308.11093](https://arxiv.org/pdf/2308.11093). ByteTrack 63.3 known and 40.9 unknown — [EffOWT, arXiv:2504.05141](https://arxiv.org/pdf/2504.05141). The TAO-OW test server was not public as of the Video OWL-ViT paper [verified, search snippet]
  - **OCTrack (2024)** extends this to open-corpus tracking with no category list [verified, search snippet] — [arXiv:2407.14047](https://arxiv.org/html/2407.14047v1)
- **TAO (ECCV 2020)**: a large-vocabulary tracking benchmark that motivated the move away from person- and car-only MOT [recalled] — [Dave et al., arXiv:2005.10356](https://arxiv.org/abs/2005.10356)
- **TETA / TETer (ECCV 2022)**: the TETA metric splits localisation, association and classification so that classification errors in long-tail classes do not swamp association quality [recalled] — [Li et al., arXiv:2207.12978](https://arxiv.org/abs/2207.12978)
- **OVTrack (CVPR 2023)**: open-vocabulary MOT with CLIP-distilled appearance. MASA reports exceeding it (35.5 → 47.3 base TETA) [verified via MASA README] — [OVTrack, arXiv:2304.08408](https://arxiv.org/abs/2304.08408); [MASA GitHub](https://github.com/siyuanliii/masa)
- **MASA (CVPR 2024)**: see Section 1. Class-agnostic matching embeddings learned from SAM proposals on unlabelled images. A third-party summary notes that the detect-then-track pipeline "may impact real-time performance" [verified] — [arXiv:2406.04221](https://arxiv.org/abs/2406.04221); [alphaXiv overview](https://alphaxiv.org/overview/2406.04221v1) (secondary)
- **Segment-and-track / VOS-based identity**:
  - **XMem (ECCV 2022)**: long-video object segmentation with an Atkinson–Shiffrin-style sensory, working and long-term memory [recalled] — [arXiv:2207.07115](https://arxiv.org/abs/2207.07115)
  - **Track-Anything (2023)** = SAM + XMem, interactive; **SAM-Track (2023)** = SAM + DeAOT + Grounding-DINO for text-prompted or automatic new-object addition [recalled] — [arXiv:2304.11968](https://arxiv.org/abs/2304.11968); [arXiv:2305.06558](https://arxiv.org/abs/2305.06558)
  - **DEVA (ICCV 2023)**: "decoupled video segmentation". Task-specific *image-level* segmentation (any detector or segmenter, including open-world ones) is combined with a *class-agnostic temporal propagation* model through bi-directional in-clip consensus. It was designed so that the segmenter can be swapped without retraining the tracker [recalled] — [Cheng et al., arXiv:2309.03903](https://arxiv.org/abs/2309.03903)
  - **Cutie (CVPR 2024)**: adds object-level memory reading (object queries) to pixel memory, for robustness to distractors and occlusion [recalled] — [arXiv:2310.12982](https://arxiv.org/abs/2310.12982)
  - **SAM 2 (2024)**: promptable video segmentation with a streaming memory bank [recalled] — [arXiv:2408.00714](https://arxiv.org/abs/2408.00714)
  - **SAMURAI (2024)**: adds Kalman-filter motion modelling and motion-aware memory selection to SAM2 for fast-moving and occluded objects. It is zero-shot and described as real-time [verified] — [arXiv:2411.11922](https://arxiv.org/html/2411.11922v2)
  - **DAM4SAM (2024)**: a distractor-aware memory for SAM2 that adds "only a small computational overhead" [verified, snippet] — [arXiv:2411.17576](https://arxiv.org/pdf/2411.17576)
  - **SAM-MT (ECCV 2026; arXiv July 2026)**: SAM2-based *multi-target* segmentation with per-target queries, a shared global representation, decoupled masked attention (to keep target identities apart) and sparse memory. It reports ">36 FPS for 10 targets", against SAM2.1-B+ dropping from about 37 FPS (1 target) to 17.8 (3 targets) and 12.4 (5 targets). The GPU is not named in the abstract [verified] — [Shen, Liu, Ding, arXiv:2607.08688](https://arxiv.org/abs/2607.08688)
  - **SAM1K (Dec 2026)**: training-free. It restricts per-object computation to adaptive windows with small per-object memory patches and shares background memory, and tracks 1024 targets 13.4–14.6x faster than full-frame SAM 2.1 or SAM 3 on one 48 GiB GPU, within 1.5 points of the original accuracy [verified] — [Ying & Ding, arXiv:2612.01656](https://arxiv.org/abs/2612.01656)
  - A benchmark on fast-moving objects (FMOX, Dec 2025) found that EfficientTAM, a lightweight SAM2, performs comparatively worse [verified, snippet] — [arXiv:2512.09633](https://arxiv.org/html/2512.09633v1)
- **Point trackers**:
  - **TAPIR (ICCV 2023)**: the paper claims point tracking faster than real time on long, high-resolution video on a modern GPU [recalled] — [arXiv:2306.08637](https://arxiv.org/abs/2306.08637). **BootsTAP (2024)** improves it with self-supervised bootstrapping on unlabelled video [recalled] — [arXiv:2402.00847](https://arxiv.org/abs/2402.00847)
  - **CoTracker (2023) / CoTracker3 (2024)**: jointly track many points with a transformer that exploits correlations between tracks, which helps with occlusion [recalled; joint-tracking description verified via DynOMo] — [arXiv:2307.07635](https://arxiv.org/abs/2307.07635); [CoTracker3, arXiv:2410.11831](https://arxiv.org/abs/2410.11831); [DynOMo, arXiv:2409.02104](https://export.arxiv.org/pdf/2409.02104)

### Inferences
- MASA is the closest fit to "class-agnostic, robust re-ID inside tracking-by-detection" for a YOLO-seg pipeline. Its adapter idea means that an existing detector's features could carry a matching embedding. Its runtime cost was not verified, and the YOLO integration would need checking.
- Running SAM2-class propagation alongside SLAM on a single consumer GPU is unlikely to be real-time with several people, given SAM2.1-B+ falling to about 12 FPS at 5 targets on (presumably) a datacentre GPU. SAM-MT (ECCV 2026) is the first claim of target-count-independent real-time operation. A cheaper alternative used by DynoSAM and VDO-SLAM is to propagate masks or labels with optical flow between detector frames.
- For an asynchronous detector (YOLO running at a lower rate than tracking), point or flow propagation of the last mask to the current frame is a direct way to bridge frames without a detection. VDO-SLAM does this for mask failures.

### Gaps
- I found no verified FPS for SAM2, EfficientTAM, SAMURAI, DEVA, Cutie or CoTracker3 on the same hardware, and none on consumer or embedded GPUs.
- I found no SLAM paper that uses CoTracker-style point tracks specifically for object *identity* (as opposed to motion segmentation).

---

## 5. Robustness: non-rigid deformation, long occlusion, crossing paths, class flips, fragmented masks, border re-entry

### Takeaway
The published tricks that most directly help are:
1. Camera-motion compensation of track predictions (BoT-SORT, StrongSORT, Deep OC-SORT, UCMCTrack). In SLAM the estimated camera pose provides this compensation directly.
2. Observation-centric re-update and recovery after loss (OC-SORT).
3. Low-score detection recovery (ByteTrack, TrackTrack).
4. Confidence-aware appearance memory, so occluded crops do not pollute the gallery (Deep OC-SORT, StrongSORT EMA).
5. Gating appearance by motion or geometry (DeepSORT, BoT-SORT).
6. Weak cues such as height and confidence for crowded scenes (Hybrid-SORT).
7. Propagating masks and points when segmentation fails (VDO-SLAM).

DanceTrack, with uniform appearance and complex non-rigid motion, is the benchmark where motion-observation methods and learned association (OC-SORT, Hybrid-SORT, MOTIP) are compared. HOTA/AssA and IDF1 are the identity-focused metrics.

### Cited Findings
- **Camera-motion compensation**: BoT-SORT warps Kalman predictions with an affine transform estimated from sparse optical-flow keypoints and RANSAC [recalled] — [arXiv:2206.14651](https://arxiv.org/abs/2206.14651). StrongSORT uses ECC [recalled] — [arXiv:2202.13514](https://arxiv.org/abs/2202.13514). Deep OC-SORT includes CMC as one of its three modules [verified] — [ar5iv 2302.11813](https://ar5iv.labs.arxiv.org/html/2302.11813). UCMCTrack moves tracking to the ground plane and absorbs camera motion into process noise, noting that IoU fails when camera motion or low frame rate stops boxes overlapping [verified] — [arXiv:2312.08952](https://arxiv.org/pdf/2312.08952)
- **Occlusion and loss**: OC-SORT's ORU and OCR are designed to repair Kalman drift accumulated while an object is unobserved and to recover the track from its last observation [recalled] — [arXiv:2203.14360](https://arxiv.org/abs/2203.14360). DynaSLAM II handles occlusion by matching to accumulated *map objects* rather than only the previous frame [verified] — [ar5iv 2010.07820](https://ar5iv.labs.arxiv.org/html/2010.07820)
- **Occluded or low-confidence detections**: ByteTrack's second pass with low-score boxes keeps occluded objects associated [recalled] — [arXiv:2110.06864](https://arxiv.org/abs/2110.06864). TrackTrack is described in later work as actively recovering low-confidence or NMS-suppressed boxes to aid association [verified, snippet] — [Self-MOTR, arXiv:2512.22105](https://arxiv.org/abs/2512.22105v1)
- **Appearance memory quality**: Deep OC-SORT's Dynamic Appearance down-weights embedding updates from low-confidence detections, and Adaptive Weighting raises appearance weight only when it is discriminative [verified] — [ar5iv 2302.11813](https://ar5iv.labs.arxiv.org/html/2302.11813). Naive ReID can *hurt* on MOT17/20 [verified] — [CMU MSCV](https://mscvprojects.ri.cmu.edu/2022team14/experiments/)
- **Crowding and crossing**: Hybrid-SORT argues that IoU and position cues become ambiguous under occlusion and clustering, and that the confidence state (which drops when one person occludes another) and the box height state help disambiguate them [verified] — [arXiv:2308.00783](https://arxiv.org/html/2308.00783v2)
- **Distractors in mask-propagation trackers**: DAM4SAM adds distractor-aware memory to SAM2 [verified, snippet] — [arXiv:2411.17576](https://arxiv.org/pdf/2411.17576). SAMURAI adds Kalman motion to SAM2 for fast and occluded targets [verified] — [arXiv:2411.11922](https://arxiv.org/html/2411.11922v2). SAM-MT uses decoupled masked attention to keep target identities free of cross-target interference [verified] — [arXiv:2607.08688](https://arxiv.org/abs/2607.08688)
- **Fragmented or missing masks**: VDO-SLAM propagates the object's tracked points to recover the mask when instance segmentation fails (tracking continued through 33 of 80 failed frames) [verified] — [ar5iv 2005.11052](https://ar5iv.labs.arxiv.org/html/2005.11052)
- **Border re-entry**: VDO-SLAM gives objects entering at the image boundary or reappearing after occlusion *new* labels, so it does not preserve identity [verified] — [ar5iv 2005.11052](https://ar5iv.labs.arxiv.org/html/2005.11052)
- **Non-rigid motion benchmark**: DanceTrack is used by Deep OC-SORT (61.3 HOTA), OA-SORT (63.1 HOTA) and MOTIP (67.5 HOTA, 57.6 AssA) [verified] — [arXiv:2302.11813](https://arxiv.org/abs/2302.11813v1); [arXiv:2603.06034](https://arxiv.org/pdf/2603.06034); [arXiv:2403.16848](https://arxiv.org/html/2403.16848v2)
- **Identity metrics**: HOTA splits into DetA (detection) and AssA (association) [recalled] — [Luiten et al., arXiv:2009.07736](https://arxiv.org/abs/2009.07736). Open-world settings use OWTA [verified] — [arXiv:2104.11221](https://arxiv.org/abs/2104.11221v2). 3D uses AMOTA/sAMOTA [recalled] — [arXiv:2008.08063](https://arxiv.org/abs/2008.08063). Dynamic SLAM papers add per-object SE(3) motion and trajectory RMSE, because MOTP ignores trajectory quality [verified] — [ar5iv 2010.07820](https://ar5iv.labs.arxiv.org/html/2010.07820); [arXiv:2501.11893](https://arxiv.org/html/2501.11893v3)

### Inferences
- **Border-crossing ID switches.** The literature points to three combined measures: (1) keep the track in a lost or out-of-view state with its last observation (OC-SORT style) instead of deleting it; (2) predict whether its 3D position is inside the camera frustum using the SLAM pose, so that re-entry is expected at the correct border; (3) on re-entry, require *both* a geometric or motion gate (3D or ground-plane Mahalanobis) *and* an appearance match before re-activation. Without (3), a new person entering from the same side is likely to steal the identity.
- **Wrong re-matches with colour re-ID.** Consistent with Deep OC-SORT and BoT-SORT, appearance should only re-rank candidates that are already geometrically plausible, and the gallery should only be updated from high-confidence, unoccluded detections. Replacing colour histograms with a learned re-ID or MASA embedding is the published direction, at extra GPU cost.
- **Class flips.** YOLO class flips between "person" and other classes break class-gated association. Class-agnostic association (MASA, TAO-OW style) treats class as a soft cost term or ignores it. This is an inference: none of the cited papers quantifies the effect of class flips.
- **Non-rigid people.** Box aspect-ratio and IoU change with pose. Hybrid-SORT's height cue and UCMCTrack's ground-plane point (foot position) are more stable than full-box IoU, and in RGB-D a 3D centroid of mask depth points is more stable still (inference).

### Gaps
- I found no study that quantifies identity switches caused specifically by *image-border* exit and re-entry under a moving handheld camera.
- I found no published comparison of colour-histogram re-ID against learned re-ID inside a SLAM tracker.

---

## 6. Reported runtimes

### Takeaway
Motion-only SORT-family trackers run at hundreds of FPS on a CPU, excluding the detector, so association cost is negligible. Re-ID embeddings and learned association bring this down to about 13–30 FPS on a GPU. SAM2-style multi-object propagation scales badly with the number of objects unless the 2026 multi-target variants are used. The dynamic-SLAM pipelines reach about 5–12 fps *excluding* segmentation and flow.

### Cited Findings
| Method (year) | Reported speed | Hardware / caveat | Source |
|---|---|---|---|
| SORT (2016) | 260 Hz | tracker only, detector excluded [recalled] | [arXiv:1602.00763](https://arxiv.org/abs/1602.00763) |
| DeepSORT (2017) | described as "high frame rates"; about half the time spent on feature extraction (from memory, unverified) | GPU for re-ID [recalled] | [arXiv:1703.07402](https://arxiv.org/abs/1703.07402) |
| ByteTrack (2021/22) | 30 FPS end-to-end | V100, includes YOLOX detector [recalled] | [arXiv:2110.06864](https://arxiv.org/abs/2110.06864) |
| OC-SORT (2022/23) | 700+ FPS | single CPU, association only [recalled] | [arXiv:2203.14360](https://arxiv.org/abs/2203.14360) |
| AB3DMOT (2020) | 207.4 FPS | KITTI, 3D association only [recalled] | [arXiv:2008.08063](https://arxiv.org/abs/2008.08063) |
| CAMELTrack (2025) | 13 FPS | learned association; "faster than previous transformer-based trackers" [verified] | [arXiv:2505.01257](https://arxiv.org/html/2505.01257v1) |
| SAM2.1-B+ (multi-target) | ~37 / 17.8 / 12.4 FPS for 1 / 3 / 5 targets | as reported by SAM-MT authors; GPU not stated in abstract [verified] | [arXiv:2607.08688](https://arxiv.org/abs/2607.08688) |
| SAM-MT (2026) | >36 FPS for 10 targets | GPU not stated in abstract [verified] | [arXiv:2607.08688](https://arxiv.org/abs/2607.08688) |
| SAM1K (2026) | 13.4–14.6x faster than full-frame SAM 2.1/3 at 1024 targets | one 48 GiB GPU; no absolute FPS in abstract [verified] | [arXiv:2612.01656](https://arxiv.org/abs/2612.01656) |
| DynaSLAM II (2021) | 80–95 ms/frame tracking (~10–12 fps), 1–20 objects | excludes segmentation CNN [verified] | [ar5iv 2010.07820](https://ar5iv.labs.arxiv.org/html/2010.07820) |
| VDO-SLAM (2020) | 5–8 fps tracking | i7 laptop CPU; segmentation and flow precomputed offline [verified] | [ar5iv 2005.11052](https://ar5iv.labs.arxiv.org/html/2005.11052) |
| DynoSAM (2025) | not found in fetched text; per-object threads | — | [arXiv:2501.11893](https://arxiv.org/html/2501.11893v3) |
| TAPIR (2023) | "faster than real-time" point tracking | modern GPU [recalled] | [arXiv:2306.08637](https://arxiv.org/abs/2306.08637) |

### Inferences
- In a SLAM tracking thread, SORT-family association (IoU, Mahalanobis, OC-SORT terms) costs essentially nothing. The real budget items are a re-ID embedding network per detection, and dense flow or mask propagation for the frames without a detection.
- Reported FPS figures are not comparable across rows: they mix association-only and detector-inclusive timings, and datacentre GPUs with laptop CPUs.

### Gaps
- No verified FPS for StrongSORT, BoT-SORT with ReID, Deep OC-SORT, Hybrid-SORT, MASA, DEVA, Cutie, XMem, SAMURAI or CoTracker3 was obtained in this session.
- No runtime numbers on embedded or consumer GPUs were found for any of the open-world or segment-and-track methods.
