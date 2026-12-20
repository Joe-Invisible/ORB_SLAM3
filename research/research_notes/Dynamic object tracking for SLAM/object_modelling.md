# Object modelling (representation) in dynamic-object SLAM and object-aware VO

Scope note for the report writer: items marked **[verified]** were read on the primary source page during this session (abstract, HTML full text, or search-result summary of the paper). Items marked **[not re-verified]** are well-known facts about classic systems written from background knowledge; their URLs point to the primary paper, but the specific numbers and details were not re-checked in this session and should be treated with caution (or dropped) if the report needs strict sourcing. Runtime numbers are only given where a source was read.

## 1. What representation families exist, and what state does each carry?

### Takeaway
Seven families recur: (a) rigid SE(3) pose/motion + sparse point cluster (VDO-SLAM, DynaSLAM II, ClusterVO, DynoSAM, TwistSLAM, MOTSLAM); (b) geometric primitives (cuboids, quadrics/ellipsoids); (c) lightweight tracks with a centroid/box state and a Kalman filter (DOT, CAOS-SLAM); (d) articulated human body models (SMPL in BodySLAM/BodySLAM++, PACE, PG-SLAM; joint-rigidity constraints in AirDOS); (e) dense per-object volumes (surfels/TSDF/octree: Co-Fusion, MaskFusion, MID-Fusion, EM-Fusion); (f) non-rigid deformation graphs (DynamicFusion, SurfelWarp); (g) dynamic radiance-field / Gaussian-splatting maps with per-primitive time-varying parameters (DynaGSLAM, CAD-SLAM, ProDyG, PG-SLAM, Flow4DGS-SLAM). The sparse-rigid family is the most mature for joint estimation with camera pose; the GS family is the most active in 2024–2026 but rarely runs at camera rate.

### Cited Findings

**(a) Rigid SE(3) + sparse points (factor-graph / BA family)**
- DynoSAM (Morris, Wang, Kliniewski, Ila; arXiv Jan 2025, rev. Nov 2025, submitted to T-RO Visual SLAM special issue) is an open-source GTSAM-based framework that jointly estimates camera poses, static structure, object motions or poses, and object points. **[verified]** — [DynoSAM arXiv 2501.11893](https://arxiv.org/html/2501.11893v3)
- DynoSAM offers two world-centric state parametrisations: the World-Centric Motion Estimator (WCME), whose state includes per-object absolute motion ^W_{k-1}H_k (SE(3)) plus world-frame static and dynamic points; and the World-Centric Pose Estimator (WCPE), which parametrises each object by its world pose ^W L_k with world-frame points. Object-centric formulations exist in the framework but are "not discussed further because of inferior performance". **[verified]** — [DynoSAM](https://arxiv.org/html/2501.11893v3)
- Points on an object are tied to its motion via ternary (WCME) or quaternary (WCPE) point–motion factors with Huber robust cost. **[verified]** — [DynoSAM](https://arxiv.org/html/2501.11893v3)
- DynoSAM characterises related systems: VDO-SLAM uses the same world-centric motion formulation (g2o-based); DynaSLAM II is object-centric with "poor object motion accuracy" (DynoSAM reports improving object pose estimation over it by 91% in rotation and 36% in translation); MVO represents dynamic points in the camera frame and motion in the object frame, with object pose defined at first observation; ClusterSLAM clusters points by temporal rigidity; AirDOS uses the world-centric rigid motion model and extends it to articulated objects. **[verified, as DynoSAM's characterisation]** — [DynoSAM](https://arxiv.org/html/2501.11893v3)
- A companion paper compares object-centric vs world-centric formulations on KITTI ("The Importance of Coordinate Frames in Dynamic SLAM", arXiv Dec 2023). **[verified: existence/topic only]** — [arXiv 2312.04031](https://arxiv.org/pdf/2312.04031)
- An incremental (iSAM-style) online successor with a hybrid factor-graph formulation building on DynoSAM's object-centric approach appeared in Sept 2025. **[verified: existence/topic only]** — [Online Dynamic SLAM with Incremental Smoothing and Mapping, arXiv 2509.08197](https://arxiv.org/html/2509.08197v1)
- VDO-SLAM (Zhang et al., arXiv 2020, rev. 2021) tracks rigid dynamic objects with full SE(3) motion "without any prior knowledge of the objects' shape or geometric models", exploits semantic information, and extracts linear velocity from the estimated motion. **[verified]** — [VDO-SLAM arXiv 2005.11052](https://arxiv.org/abs/2005.11052)
- ClusterVO (Huang et al., CVPR 2020) is stereo VO that "simultaneously clusters and estimates the motion of both ego and surrounding rigid clusters/objects", online, frame by frame, using a heterogeneous CRF over semantic, spatial and motion cues, and solves camera and object poses in a sliding window; it does not impose object shape/model priors. **[verified]** — [ClusterVO arXiv 2003.12980](https://arxiv.org/abs/2003.12980)
- DynaSLAM II (Bescos et al., RA-L 2021) builds on ORB-SLAM2 (stereo/RGB-D), represents each object by an SE(3) pose anchored at the centroid of its 3D points plus a velocity, and jointly optimises camera, object and points in a tightly coupled BA; objects come from instance segmentation of a priori dynamic classes. **[not re-verified]** — [DynaSLAM II arXiv 2010.07820](https://arxiv.org/abs/2010.07820)
- TwistSLAM (Gonzalez et al., RA-L 2022) represents objects as rigid clusters whose motion is constrained by mechanical joints/twists (e.g., cars constrained to planar motion), on top of ORB-SLAM2-style stereo SLAM. **[not re-verified]** — [TwistSLAM arXiv 2202.12384](https://arxiv.org/abs/2202.12384)
- MOTSLAM (Zhang et al., IROS 2022) is monocular dynamic SLAM using 2D/3D detections plus learned single-image depth for dynamic object points to recover object SE(3) motion. **[not re-verified]** — [MOTSLAM arXiv 2210.02038](https://arxiv.org/abs/2210.02038)

**(b) Primitives: cuboids and quadrics**
- CubeSLAM (Yang & Scherer, T-RO 2019) represents objects as 3D cuboids (9-DoF pose + dimensions) generated from 2D boxes and vanishing points, jointly optimised with camera poses and points; it includes a dynamic-object variant with motion constraints for cars. **[not re-verified]** — [CubeSLAM arXiv 1806.00557](https://arxiv.org/abs/1806.00557)
- QuadricSLAM (Nicholson et al., RA-L 2019) represents static objects as dual quadrics (ellipsoids, 9 DoF) constrained by 2D bounding boxes. OA-SLAM (Zins et al., ISMAR 2022) uses ellipsoid objects on ORB-SLAM2 for relocalisation. Both target static objects. **[not re-verified]** — [QuadricSLAM arXiv 1804.04011](https://arxiv.org/abs/1804.04011); [OA-SLAM arXiv 2209.08338](https://arxiv.org/abs/2209.08338)
- DynoSAM lists DynaQuadric among related work using quadric representations for dynamic objects. **[verified: mention only]** — [DynoSAM](https://arxiv.org/html/2501.11893v3)

**(c) Track-level (centroid/box + Kalman) representations**
- CAOS-SLAM (Borghi et al., arXiv 19 Oct 2026) extends ORB-SLAM3 with a hybrid perception pipeline; each object is a persistent track with a propagated mask, predicted in the world frame with a Kalman filter, carrying an estimated trajectory and velocity that are used to reject dynamic features. **[verified, abstract level]** — [CAOS-SLAM arXiv 2610.26633](https://arxiv.org/abs/2610.26633)
- DOT (Ballester et al., ICRA 2021) combines instance segmentation with multi-view geometry to track objects and propagate masks between segmentation frames, for use as a front end to ORB-SLAM2. **[not re-verified beyond search result]** — [DOT arXiv 2010.00052](https://arxiv.org/pdf/2010.00052)

**(d) Articulated / human body models**
- BodySLAM (Henning et al., ECCV 2022) jointly estimates human body position, SMPL shape and posture, and camera trajectory in one factor graph from monocular video, with a motion model that forms a prior on future body parameters from previous centre poses/postures and helps recover scene scale. **[verified via search summary of the paper]** — [BodySLAM arXiv 2205.02301](https://arxiv.org/pdf/2205.02301.pdf)
- BodySLAM++ (Henning, Choi, Schaefer, Leutenegger; IROS 2023) extends this to visual-inertial (OKVIS2), estimating the human's 6D pose and posture together with the camera state. **[verified]** — [BodySLAM++ arXiv 2309.01236](https://arxiv.org/abs/2309.01236)
- PACE (2023) optimises global human motion and full camera trajectory jointly, reducing 2D pose errors, increasing likelihood under a learned human motion prior, and matching background features; the prior regularises camera trajectory and informs global scale. **[verified via search summary]** — [PACE arXiv 2310.13768](https://arxiv.org/pdf/2310.13768)
- AirDOS extends the world-centric rigid motion model to articulated objects (as characterised by DynoSAM). **[verified as characterisation]** — [DynoSAM](https://arxiv.org/html/2501.11893v3); primary: [AirDOS arXiv 2109.09903](https://arxiv.org/abs/2109.09903) **[not re-verified]**
- SMPL parameterises 23 joints plus a root joint, each by a 3D rotation. **[verified via search summary]** — [BodySLAM](https://arxiv.org/pdf/2205.02301.pdf)

**(e) Dense per-object volumes**
- Co-Fusion (Rünz & Agapito, ICRA 2017), MaskFusion (Rünz et al., ISMAR 2018): one surfel model per object, each with its own SE(3) pose tracked by ICP + photometric alignment; Co-Fusion segments by motion (and/or semantics), MaskFusion by Mask R-CNN instances. MID-Fusion (Xu et al., ICRA 2019) uses per-object octree-based volumetric (TSDF-like) maps; EM-Fusion (Strecke & Stückler, ICCV 2019) uses per-object TSDF volumes with probabilistic (EM) data association. All are RGB-D and assume rigid objects. **[not re-verified]** — [Co-Fusion arXiv 1706.06629](https://arxiv.org/abs/1706.06629); [MaskFusion arXiv 1804.09194](https://arxiv.org/abs/1804.09194); [MID-Fusion arXiv 1812.07976](https://arxiv.org/abs/1812.07976)

**(f) Non-rigid deformation graphs**
- DynamicFusion (Newcombe et al., CVPR 2015) and SurfelWarp (Gao & Tedrake, RSS 2019) represent a single deforming surface as a canonical model (TSDF or surfels) warped by a sparse deformation graph of local SE(3) transforms; they assume a single dominant object in a close-range RGB-D view and do not jointly estimate a static map. **[not re-verified]** — [DynamicFusion CVPR 2015](https://openaccess.thecvf.com/content_cvpr_2015/html/Newcombe_DynamicFusion_Reconstruction_and_2015_CVPR_paper.html); [SurfelWarp arXiv 1904.13073](https://arxiv.org/abs/1904.13073)

**(g) Dynamic Gaussian-splatting / radiance-field SLAM (2024–2026)**
- DynaGSLAM (Li et al., arXiv Mar 2025): each dynamic Gaussian has a time-varying mean modelled as a cubic Hermite spline (plus per-Gaussian opacity, covariance, spherical harmonics); spline parameters (position and velocity at last and current frames) are updated analytically, without iterative optimisation; dynamic Gaussians are managed separately from static ones. Camera poses come from DynoSAM, unmodified. **[verified]** — [DynaGSLAM arXiv 2503.11979](https://arxiv.org/html/2503.11979v1)
- CAD-SLAM (arXiv May 2025) models each dynamic object with a temporal Gaussian representation, separate from the static map. **[verified via search summary]** — [CAD-SLAM arXiv 2505.19420](https://arxiv.org/html/2505.19420v2)
- ProDyG (arXiv Sept 2025) uses motion scaffolds driving dynamic Gaussians. **[verified via search summary]** — [ProDyG arXiv 2509.17864](https://arxiv.org/pdf/2509.17864v1)
- PG-SLAM (arXiv Nov 2024, RGB-D) reconstructs non-rigid humans and rigid objects separately from the static background, using SMPL (root-joint motion) for humans. **[verified via search summary]** — [PG-SLAM arXiv 2411.15800](https://arxiv.org/html/2411.15800v1)
- Flow4DGS-SLAM (CVPR 2026) separates dynamic from static Gaussians via a camera-induced motion decomposition on optical flow. **[verified via search summary]** — [Flow4DGS-SLAM CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_Flow4DGS-SLAM_Optical_Flow-Guided_4D_Gaussian_Splatting_SLAM_CVPR_2026_paper.pdf)
- Many dynamic GS-SLAM systems (DG-SLAM, DGS-SLAM, Gassidy, VINGS-Mono's "dynamic object eraser") remove dynamic content rather than modelling it. **[verified via search summary]** — [DG-SLAM](https://arxiv.org/html/2411.08373v1); [DGS-SLAM](https://arxiv.org/html/2411.10722v1); [Gassidy](https://arxiv.org/html/2411.15476v1); [VINGS-Mono](https://arxiv.org/pdf/2501.08286)

### Inferences
- The state carried scales with ambition: track-level (centroid, velocity, extent; ~6–9 scalars) → rigid SE(3) + N points (6 + 3N) → SMPL (≈ 6 root + 69 pose + 10 shape) → dense volume / deformation graph / thousands of Gaussians. Only the first two have been embedded inside a tightly-coupled SLAM back end at moderate cost; the dense families are mostly RGB-D and GPU-bound.
- The user's RGB-D "centroid + covariance" Gaussian state is closest to family (c), and CAOS-SLAM (ORB-SLAM3, RGB-D, world-frame KF tracks) is the nearest published analogue found.

### Gaps
- Exact state definitions and runtimes of DynaSLAM II, TwistSLAM, MOTSLAM, CubeSLAM, MaskFusion, MID-Fusion, EM-Fusion were not re-read this session.
- No 2024–2026 survey dedicated to dynamic-object representations was found; the closest are a semantic visual SLAM survey ([arXiv 2510.00783](https://arxiv.org/html/2510.00783v1)) and an embedded semantic SLAM survey ([arXiv 2505.12384](https://arxiv.org/html/2505.12384v1)), not read in full.

## 2. Which representations are category-agnostic, and how are object hypotheses obtained without a fixed class list?

### Takeaway
Category-agnosticism almost always comes from motion cues (optical/scene flow inconsistent with ego-motion, rendering inconsistency) or geometric clustering, sometimes used to prompt a class-agnostic segmenter (SAM2). Systems built on closed-set instance segmentation (DynoSAM with YOLOv8, DynaSLAM II, MaskFusion) are agnostic in their back-end representation but not in their object proposals. Hybrid "known classes + unknown by clustering/motion" pipelines are the 2025–2026 trend.

### Cited Findings
- DynoSAM requires instance masks as input (YOLOv8 named), tracks masks over time for consistent labels (user can substitute their own tracker), and decides which segmented objects are moving using scene flow (after Zhang et al.), noting this can be swapped for learning-based methods; dense optical flow from RAFT and dense depth are required. **[verified]** — [DynoSAM](https://arxiv.org/html/2501.11893v3)
- DynaGSLAM detects dynamic regions from RAFT optical flow, producing a 2D motion mask lifted to 3D with depth; coarse motion blobs from flow gradients are refined by SAM2 prompted with a click at each blob's centroid — effectively class-agnostic. **[verified]** — [DynaGSLAM](https://arxiv.org/html/2503.11979v1)
- ProDyG builds keyframe-based coarse motion masks from optical flow and uses them as SAM2 prompts. **[verified via search summary]** — [ProDyG](https://arxiv.org/pdf/2509.17864v1)
- CAD-SLAM detects dynamic objects by checking consistency between rendered historical maps and new observations, avoiding semantic priors, and uses that signal to prompt fine segmentation ("category-agnostic, instantaneous dynamic identification"). **[verified via search summary]** — [CAD-SLAM](https://arxiv.org/html/2505.19420v2)
- Flow4DGS-SLAM fits a camera ego-motion model to optical flow to obtain a category-agnostic motion mask. **[verified via search summary]** — [Flow4DGS-SLAM](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_Flow4DGS-SLAM_Optical_Flow-Guided_4D_Gaussian_Splatting_SLAM_CVPR_2026_paper.pdf)
- CAOS-SLAM runs panoptic segmentation on demand; regions left unclassified are clustered using depth, and each cluster becomes an "unknown" object track; it reports up to 59% lower localisation error in scenes with unknown dynamic objects. **[verified]** — [CAOS-SLAM](https://arxiv.org/abs/2610.26633)
- ClusterVO clusters points into rigid objects with a CRF using semantic, spatial and motion cues, without object shape priors. **[verified]** — [ClusterVO](https://arxiv.org/abs/2003.12980)
- "Dynamic Semantic VSLAM with Known and Unknown Objects" (arXiv Dec 2024) addresses the same known/unknown split. **[verified: title/topic only]** — [arXiv 2412.14359](https://arxiv.org/html/2412.14359v1)
- Co-Fusion can segment objects purely by motion (multi-model ICP residuals) as an alternative to semantic masks. **[not re-verified]** — [Co-Fusion](https://arxiv.org/abs/1706.06629)

### Inferences
- For a YOLO-seg front end, the cheapest path to class-agnosticism is the CAOS-SLAM pattern: keep YOLO for known classes (people), and create "unknown" tracks from depth clusters or from regions whose features fail the ego-motion epipolar/reprojection check. Dense RAFT + SAM2 pipelines (DynoSAM, DynaGSLAM) are much heavier.
- Monocular systems cannot use depth clustering directly; motion-residual (epipolar / flow) cues are the agnostic signal available there.

### Gaps
- Runtime of the SAM2 / RAFT segmentation stages was not separately reported in what was read.
- Did not verify whether CAOS-SLAM handles monocular input (abstract says RGB-D).

## 3. How do systems handle non-rigid objects (e.g. walking people)?

### Takeaway
Five strategies: (i) treat as outliers and mask out (most dynamic SLAM and many dynamic GS-SLAM); (ii) approximate as a rigid body with a dominant motion (DynoSAM, VDO-SLAM, DynaSLAM II — explicitly stated as a limitation by DynoSAM); (iii) part-wise rigid / articulated with joint constraints (AirDOS, SMPL-based BodySLAM/BodySLAM++/PACE/PG-SLAM); (iv) dense deformation fields (DynamicFusion, SurfelWarp) or per-primitive free motion (DynaGSLAM-style per-Gaussian splines); (v) track only a centroid/extent with a KF (CAOS-SLAM, DOT-style), which is indifferent to articulation.

### Cited Findings
- DynoSAM states it "is currently designed to estimate the motion of rigid-bodies"; non-rigid cases need "a more comprehensive approach"; a cyclist works only because it has a predominant motion. Humans appear only in TartanAir scenes. **[verified]** — [DynoSAM](https://arxiv.org/html/2501.11893v3)
- DynaGSLAM's per-Gaussian spline motion does not explicitly enforce rigidity, so each Gaussian can move independently (which in principle accommodates deforming people); it is evaluated on TUM walking sequences and Bonn, which contain walking people. **[verified]** — [DynaGSLAM](https://arxiv.org/html/2503.11979v1)
- PG-SLAM treats humans as non-rigid (SMPL-driven) and other objects as rigid, separately from the background. **[verified via search summary]** — [PG-SLAM](https://arxiv.org/html/2411.15800v1)
- BodySLAM/BodySLAM++ model people with SMPL posture and shape, providing articulated non-rigid modelling and a scale cue for monocular SLAM. **[verified]** — [BodySLAM](https://arxiv.org/pdf/2205.02301.pdf); [BodySLAM++](https://arxiv.org/abs/2309.01236)
- OS-SLAM (Sensors, Aug 2025) combines optical-flow motion segmentation with instance segmentation and explicitly targets non-rigid moving objects. A Dec 2025 Sensors paper separates rigid and non-rigid object factors in a factor graph, relying on YOLO category division. **[verified via search summary only]** — [OS-SLAM (PMC)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12390504/); [Rigid point-set modelling + YOLO (PMC)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12788295/)
- DynoSAM notes WCPE is sensitive to object pose initialisation because centroids of partial views are used. **[verified]** — [DynoSAM](https://arxiv.org/html/2501.11893v3)

### Inferences
- For walking people, a rigid SE(3) fit to ORB points on a body is poorly conditioned: limbs move relative to the torso, so point–motion residuals become structured outliers. A centroid+extent state (the user's current Gaussian approach) is robust to articulation at the cost of no orientation estimate; an SMPL-based state is the principled upgrade but requires a 2D/3D pose estimator per person.
- Partial-view centroid bias (noted by DynoSAM) also affects centroid-based trackers: the visible-point centroid shifts as a person turns or is occluded, which is a plausible contributor to inflated position noise.

### Gaps
- No found system demonstrates real-time, category-agnostic, non-rigid object modelling (beyond centroid tracking) inside a monocular SLAM back end.

## 4. What per-object motion models are used, and how is time handled?

### Takeaway
Constant velocity / constant SE(3) motion between consecutive frames is the default (as a smoothing factor in factor graphs or as KF process model). Alternatives: constant-acceleration splines (DynaGSLAM), mechanically constrained twists (TwistSLAM), learned human motion priors (BodySLAM, PACE). Time is mostly discrete per-frame; continuous-time splines appear in GS-based work.

### Cited Findings
- DynoSAM WCME uses an object smoothing factor r_δH penalising change between consecutive object motions (constant motion in world frame); WCPE uses a pose smoothing factor r_δLL on consecutive poses. The authors state this zero-acceleration model "cannot capture motions of accelerating objects as accurately". **[verified]** — [DynoSAM](https://arxiv.org/html/2501.11893v3)
- DynaGSLAM: cubic Hermite spline per dynamic Gaussian for interpolation and extrapolation (prediction to τ > t); current velocity under constant-acceleration, falling back to constant velocity without history; the authors "sacrifice some complexity of the motion model" for efficiency, and report artifacts on long extrapolation. **[verified]** — [DynaGSLAM](https://arxiv.org/html/2503.11979v1)
- CAOS-SLAM: world-frame Kalman prediction of tracks, combined with depth consistency and appearance similarity for propagation between panoptic updates. **[verified]** — [CAOS-SLAM](https://arxiv.org/abs/2610.26633)
- BodySLAM: motion model using shape parameters and previous centre poses/postures to form a prior on future body parameters; BodySLAM++ adds IMU factors and real-time estimation/propagation of human states. **[verified via search summary]** — [BodySLAM](https://arxiv.org/pdf/2205.02301.pdf); [BodySLAM++](https://arxiv.org/pdf/2309.01236)
- PACE: learned human motion prior in joint optimisation. **[verified via search summary]** — [PACE](https://arxiv.org/pdf/2310.13768)
- TwistSLAM: motion constrained by mechanical joints (twist parameterisation). **[not re-verified]** — [TwistSLAM](https://arxiv.org/abs/2202.12384)
- VDO-SLAM derives object linear velocity from the estimated SE(3) motion. **[verified]** — [VDO-SLAM](https://arxiv.org/abs/2005.11052)

### Inferences
- For people at camera rate, constant-velocity of the centroid in the world frame (KF) is the common, adequate choice; ORB-SLAM3's visual-inertial mode gives a metric world frame for this in monocular-inertial mode.

### Gaps
- No study found that compares motion models (CV vs CA vs learned) for pedestrians inside SLAM.

## 5. Which representations are reported to run in real time, on what hardware?

### Takeaway
Reported real-time (≥ ~15 FPS) systems found this session: CAOS-SLAM (median 30 FPS, laptop, ORB-SLAM3 + RGB-D, track-level representation) and BodySLAM++ (15+ FPS, Intel i7 CPU, SMPL + VI). The rigid factor-graph DynoSAM is not real-time (front end ~150 ms/frame + ~250 ms per object refinement; back end seconds). DynaGSLAM calls itself real-time but reports 347 ms/frame mapping and 95 ms/frame localisation on an RTX 3090 Ti.

### Cited Findings
- CAOS-SLAM: "median of 30 FPS on a laptop"; laptop model/GPU not stated in the abstract. **[verified]** — [CAOS-SLAM](https://arxiv.org/abs/2610.26633)
- BodySLAM++: "real-time performance at 15+ frames per second on an Intel i7-model CPU"; +26% human state and +12% camera state accuracy vs baselines on a custom indoor dataset with mocap ground truth. **[verified]** — [BodySLAM++](https://arxiv.org/abs/2309.01236)
- DynoSAM: feature tracking < 50 ms; camera + all object motion estimation averages 100 ms; object motion refinement ~250 ms per object; full-batch back end 80–700 s; sliding-window back end (window 20) ~16 s; hardware not stated in the read excerpt. Back end is full-batch; incremental inference left to future work. Without IMU, estimation diverges on VIODE. **[verified]** — [DynoSAM](https://arxiv.org/html/2501.11893v3)
- DynaGSLAM (TUM fr3_walking_xyz, single RTX 3090 Ti 24 GB): mapping 347 ms/frame, localisation 95 ms/frame, 2.6 GB memory, 22K Gaussians; vs SplaTAM 1027 ms/frame and RTG-SLAM 555 ms/frame. Memory is higher than baselines due to SAM2 and RAFT. TUM depth was replaced with DepthAnythingV2 because of unreliability. **[verified]** — [DynaGSLAM](https://arxiv.org/html/2503.11979v1)
- ClusterVO describes itself as online but the abstract gives no Hz figure; VDO-SLAM's abstract gives no FPS figure. **[verified]** — [ClusterVO](https://arxiv.org/abs/2003.12980); [VDO-SLAM](https://arxiv.org/abs/2005.11052)
- Object-motion evaluation (relevant across families): DynoSAM reports translation/rotation RMSE per sequence and proposes a Motion Error (ME) that compares GT and estimated motion expressed in the GT object frame, "agnostic to how each system defines the object frame"; camera accuracy uses ATE/RPE via evo. Datasets: KITTI tracking, Oxford Multimotion (OMD), TartanAir Shibuya, VIODE. DynaGSLAM evaluates on OMD, TUM RGB-D dynamic and Bonn. **[verified]** — [DynoSAM](https://arxiv.org/html/2501.11893v3); [DynaGSLAM](https://arxiv.org/html/2503.11979v1)

### Inferences
- Real-time claims correlate with representation weight: track-level (CAOS-SLAM) and compact parametric (SMPL with CPU optimisation in BodySLAM++) reach camera rate; dense GS / full rigid BA with dense flow do not, on reported hardware. "Real-time" in the GS literature often refers to rendering speed or a few Hz, so claims must be checked against ms/frame tables.
- The user's setting (YOLO-seg 320x320 off the tracking thread, ORB-SLAM3) matches the CAOS-SLAM design point most closely; BodySLAM++ indicates SMPL-level human modelling is feasible on CPU at ~15 FPS in a VI system, though only for tracked humans with a pose estimator.

### Gaps
- Runtimes for DynaSLAM II, VDO-SLAM, ClusterVO, TwistSLAM, MaskFusion, MID-Fusion, EM-Fusion, CubeSLAM were not obtained from primary sources this session (abstracts read did not contain them; others not fetched).
- DynoSAM hardware for its timing numbers was not in the excerpt read.
- CAD-SLAM, ProDyG, PG-SLAM, Flow4DGS-SLAM runtimes not checked.
