# Object state estimation and optimisation in dynamic-object SLAM

Scope: estimation back-ends for dynamic objects (factor graphs, BA error terms, filtering vs smoothing, motion priors, non-rigid handling, monocular issues, real-time engineering, and whether object estimates feed back into the camera pose). Year flags are given per method. "Reported" items come from the cited paper; items under "Inferences" are this researcher's reasoning.

Research note: the full texts of DynaSLAM II, VDO-SLAM, AirDOS, DynoSAM and the 2025 incremental DynoSAM follow-up were read (via ar5iv / arXiv HTML). CubeSLAM, ClusterSLAM, ClusterVO, MOTSLAM, TwistSLAM, RigidFusion, SLAHMR/WHAM/TRAM, BodySLAM++ and CAOS-SLAM were covered only through abstracts or search snippets, so their formulation details are thinner and flagged in Gaps.

## 1. Factor-graph / bundle-adjustment formulations (variables and factors)

### Takeaway
Two families dominate. The **object-pose (object-centric) family** (DynaSLAM II, MOTSLAM, TwistSLAM, CubeSLAM) keeps a per-frame object pose plus points stored once in the object frame, tied together by a constant-velocity prior. The **world-centric motion family** (VDO-SLAM, DynoSAM) keeps world-frame dynamic points and a per-object SE(3) motion H between frames, linked by a ternary "point-on-rigid-body" factor and a smooth-motion factor. DynoSAM (2025) shows the two world-centric variants reach near-identical accuracy, while the pose-based one is more sensitive to object pose initialisation. All of them assume per-object rigidity.

### Cited Findings
**DynaSLAM II (Bescos, Campos, Tardós, Neira; arXiv Oct 2020, RA-L 2021; stereo / RGB-D, built on ORB-SLAM2)**
- BA variables: camera poses T_CW, a per-observation object pose T_WO for each object, object linear and angular velocities (v, w), static map points X_W, and object points X_O stored in the object frame. — [DynaSLAM II (ar5iv)](https://ar5iv.labs.arxiv.org/html/2010.07820)
- The object-frame point representation reduces the parameter count from N = 6Nc + Nc×No×3Nop to N' = 6Nc + Nc×6No + No×3Nop, because points are stored once per object instead of once per camera. — [DynaSLAM II](https://ar5iv.labs.arxiv.org/html/2010.07820)
- Error terms: static reprojection error; object-point reprojection error (camera pose ∘ object pose ∘ object-frame point); a constant-velocity prior between consecutive velocity estimates; and an object-point consistency term linking consecutive object poses through ΔT = exp(velocity × Δt). Huber kernels are used. Reprojection covariances come from keypoint scale, and motion-term covariances come from the time interval between observations. — [DynaSLAM II](https://ar5iv.labs.arxiv.org/html/2010.07820)
- Trajectories track one reference point per object (the centre of mass at first observation). 3D bounding boxes are decoupled from the trajectory. They are initialised from two near-perpendicular planes, with a class-based dimension prior when only one plane is found. They are refined by minimising the distance between the projected 3D box and the CNN 2D box, and refinement needs at least 3 observing keyframes. — [DynaSLAM II](https://ar5iv.labs.arxiv.org/html/2010.07820)

**VDO-SLAM (Zhang, Henein, Mahony, Ila; arXiv May 2020; RGB-D / stereo with learned depth)**
- Variables: camera poses X_k, static and dynamic 3D points m_k^i (dynamic points are re-instantiated each frame in the world frame), and one world-frame object motion H_k^l per object per frame, all parameterised in se(3). The object pose is not a variable. — [VDO-SLAM (ar5iv)](https://ar5iv.labs.arxiv.org/html/2005.11052)
- Factors: 3D point measurement e = X_k^{-1} m − z (from depth); odometry between camera poses; a ternary "point on a rigid body" motion factor e = m_k − H_k m_{k−1}; and a smooth-motion factor e = H_{k−1}^{-1} H_k that penalises abrupt motion changes (motivated by vehicle dynamics). Huber on all terms. — [VDO-SLAM](https://ar5iv.labs.arxiv.org/html/2005.11052)
- The world-frame motion is the body-frame pose change conjugated by the object pose, H^0 = L^0_{k−1} · H^{L}_{k−1,k} · (L^0_{k−1})^{-1}. This makes the formulation model-free: no shape or object-frame definition is needed. — [VDO-SLAM](https://ar5iv.labs.arxiv.org/html/2005.11052)

**DynoSAM (Morris, Wang, Kliniewski, Ila; arXiv Jan 2025, v3 Nov 2025, submitted to T-RO; GTSAM-based, open source)**
- World-Centric Motion Estimator (WCME, the VDO-SLAM formulation): camera pose prior, odometry between factors, 3D point measurement factors, a ternary object-motion factor, and an object smoothing factor that enforces constant world-frame motion. — [DynoSAM (arXiv HTML)](https://arxiv.org/html/2501.11893v3)
- World-Centric Pose Estimator (WCPE, proposed): replaces motion variables with object pose variables. It uses a quaternary motion factor (the pose-to-pose relation substituted into the ternary factor) and a pose smoothing factor. Object-centric formulations from the authors' earlier work exist in the framework but are "not discussed further due to their inferior performance". Huber on all robust costs. — [DynoSAM](https://arxiv.org/html/2501.11893v3)
- WCME vs WCPE: "Across all sequences the average error difference is only 0.06 m in translation and 0.11° in rotation". WCPE degrades on KITTI 03, 06 and 20, which the authors attribute to "its sensitivity to object pose initialization". — [DynoSAM](https://arxiv.org/html/2501.11893v3)
- Stated limitation: the constant motion model is "akin to a constant velocity model, i.e. zero acceleration", so it captures accelerating objects poorly. The method is designed for rigid bodies. — [DynoSAM](https://arxiv.org/html/2501.11893v3)

**Online Dynamic SLAM with Incremental Smoothing and Mapping (Morris, Wang, Ila; arXiv Sep 2025; DynoSAM follow-up)**
- "Hybrid" formulation: dynamic points are stored as static variables in a fixed embedded object frame L_e. A hybrid motion factor r_H = z_3D − X_k^{-1} H_k^W L_e^W m^{L_e} connects them to a world-centric motion H_k. A ternary smoothing factor gives a constant-motion prior in the body frame. Each dynamic point is a leaf node, which keeps Bayes-tree cliques small. — [Online Dynamic SLAM with iSAM (arXiv HTML)](https://arxiv.org/html/2509.08197)
- Bayes-tree analysis shows that the naive world-centric formulation creates large cliques spanning all objects, which is costly for incremental (iSAM2) inference. — [Online Dynamic SLAM with iSAM](https://arxiv.org/html/2509.08197)

**AirDOS (Qiu, Wang, Wang, Henein, Scherer; ICRA 2022; stereo)**
- Variables: camera poses, static landmarks, dynamic points, rigid segment lengths s^{ij}, and per-rigid-part SE(3) motions T_l. Factors: reprojection; a rigidity factor |‖p_i − p_j‖ − s^{ij}| (the distance between two points on the same rigid part stays constant); and a motion factor p_{k+1} − T_l p_k (points on one rigid part share one motion). — [AirDOS (ar5iv)](https://ar5iv.labs.arxiv.org/html/2109.09903)

**TwistSLAM (Gonzalez, Marchand, Kacete, Royan; RA-L 2022; stereo)**
- Groups points into semantic clusters and models links between clusters as mechanical joints (from the 12 ISO 3952 joint types) chosen per class. Joints block some of an object's degrees of freedom when its twist (velocity) is estimated, which reduces noise. A constrained BA jointly refines object poses, velocities and camera poses under the joint constraints. — [TwistSLAM (arXiv 2202.12384)](https://arxiv.org/abs/2202.12384)

**MOTSLAM (arXiv Oct 2022; monocular, ORB-SLAM3-based)**
- Runs 2D + 3D bounding-box multi-object tracking first to create initial 3D objects, uses single-view depth estimation, and jointly optimises camera poses, object poses, and static and dynamic map points in a "novel bundle adjustment". It claims best monocular results on KITTI for both ego-motion and object tracking. — [MOTSLAM (arXiv 2210.02038)](https://arxiv.org/pdf/2210.02038)

**ClusterVO (CVPR 2020; stereo)**
- Jointly estimates the camera and multiple moving clusters of point landmarks. Points are assigned to clusters by a heterogeneous CRF combining semantic boxes, spatial affinity and motion consistency, run online every frame. It notes that ORB-SLAM2-style keyframe rules are insufficient for fast-moving clusters. — [ClusterVO (arXiv 2003.12980)](https://arxiv.org/pdf/2003.12980)

**Additional 2024–2026 work surfaced (abstract or snippet level only)**
- "Visual SLAMMOT Considering Multiple Motion Models" (arXiv 2411.19134, 2024) appeared in search results. Its title indicates multiple-motion-model SLAM+MOT, but the content was not verified. — [arXiv 2411.19134](https://arxiv.org/pdf/2411.19134)
- "Dynamic SLAM by Combining Rigid Feature Point Set Modeling and YOLO" (MDPI Sensors, 2025/26) reportedly includes factors for both rigid and non-rigid objects in a factor-graph SLAM. It relies on YOLO classes. — [Sensors doi 10.3390/s26010235](https://doi.org/10.3390/s26010235)

### Inferences
- In the papers read, the core error terms reduce to three ingredients: (a) a measurement factor tying an object-attached point to the camera (reprojection for features, 3D residual for depth); (b) a rigidity/motion factor tying points to one object transform; and (c) a temporal prior (constant velocity, smooth motion, or constant twist). This is the minimal set an ORB-SLAM3/g2o extension would need.
- For the user's g2o local BA, the DynaSLAM II layout (object pose vertices per keyframe, object-frame point vertices, a velocity vertex with a constant-velocity edge) is the closest structural fit. It was implemented on ORB-SLAM2 with g2o, with a Huber kernel and time-scaled covariances.
- The user's current per-person Gaussian centroid + covariance is a degenerate (translation-only, point-mass) version of these models. Adding a centroid-velocity vertex with a constant-velocity edge gives a 3-DoF analogue of DynaSLAM II's motion prior, without needing rigid object-frame points.

### Gaps
- CubeSLAM's exact dynamic-object factors (cuboid measurement factor, piecewise constant-velocity motion model) were not retrieved from the primary paper. A blog note only says it uses a cuboid model with piecewise constant velocity. — [patrick-llgc notes](https://patrick-llgc.github.io/Learning-Deep-Learning/paper_notes/cluster_vo.html)
- ClusterSLAM, RigidFusion, MOTSLAM's exact factor equations, and TwistSLAM's runtime were not retrieved.
- No source was found that compares the DynaSLAM II object-frame formulation and the VDO-SLAM world-centric formulation head-to-head on identical front-ends, apart from DynoSAM's cross-system tables.

## 2. Filtering approaches (EKF/UKF/IMM/PF, RFS) and when filtering is preferred

### Takeaway
Within visual dynamic SLAM, filters mostly appear in the **front-end** (propagating masks or tracks between detections, gating associations), with the object state then dropped or handed to an optimiser. Random-finite-set filters (PHD, δ-GLMB, PMBM) are the main principled multi-object treatment, mostly from the radar/lidar and multi-robot literature. Recent real-time ORB-SLAM3 extensions (CAOS-SLAM, 2026) use a world-frame Kalman prediction only to keep object tracks alive and to reject dynamic features.

### Cited Findings
- CAOS-SLAM (Borghi et al., arXiv Oct 2026, ORB-SLAM3 extension, RGB-D): runs panoptic segmentation on demand. Unclassified regions are grouped into unknown objects by depth clustering. Between panoptic updates, tracks are propagated by a world-frame Kalman prediction plus depth consistency and appearance similarity. Object trajectories and velocities are estimated, and object motion is used to reject dynamic features before SLAM. It reports a median 30 FPS on a laptop and up to 59% lower localisation error than prior dynamic vSLAM with unknown dynamic objects (88% in heavily occluded scenes). — [CAOS-SLAM (arXiv 2610.26633)](https://arxiv.org/abs/2610.26633)
- A δ-GLMB filter has been used in visual SLAM to track the masks of dynamic objects detected by Yolact++. The authors describe it as combining RFS theory with multiple-hypothesis tracking. — [Dynamic Object Tracking and Masking for Visual SLAM (ResearchGate)](https://www.researchgate.net/publication/350085729_Dynamic_Object_Tracking_and_Masking_for_Visual_SLAM)
- Mullane, Vo et al. treat static and dynamic features as one augmented random finite set propagated with a Bayes recursion (collaborative multi-vehicle SLAM with moving-object tracking, ICRA 2013). — [MVW CSLAM ICRA13](https://ba-ngu.vo-au.com/vo/MVW_CSLAM_ICRA13.pdf)
- An extended-object PMBM filter has been used to track moving objects (Gaussian-process extent model) while mapping the static scene with an occupancy grid. RFS-based distributed multirobot SLAM pairs a forward PMBM filter with a backward multi-Bernoulli smoother for extended objects. — [RFS approach to Bayesian SLAM (ResearchGate)](https://www.researchgate.net/publication/224217804_A_Random-Finite-Set_Approach_to_Bayesian_SLAM); [RFS distributed multirobot SLAM](https://www.researchgate.net/publication/342647279_Random-Finite-Set-Based_Distributed_Multirobot_SLAM)
- For manoeuvring targets, a 2025 multiple-model trajectory PMBM filter (jump-Markov models inside trajectory RFS) reports better results than TPMBM, MM-PMBM and δ-GLMB. — [MM-TPMBM (Sci. Rep. 2025)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12714792/)
- DynoSAM explicitly lists its constant-velocity (zero-acceleration) smoothing prior as a limitation for accelerating objects. — [DynoSAM](https://arxiv.org/html/2501.11893v3)

### Inferences
- Filtering suits per-object states that are cheap (centroid, velocity, extent), need low latency, and are only loosely coupled to the camera. That matches the user's per-person Gaussian. Sliding-window smoothing pays off when many feature measurements constrain an object's full SE(3) motion and are to be fused with the camera states (DynaSLAM II, VDO-SLAM, DynoSAM).
- For people, whose walking speed and heading change often, an IMM (constant-velocity + near-stationary + turning models) or a multiple-model PMBM is the natural filtering upgrade from a single constant-velocity Kalman model. This is supported indirectly by DynoSAM's stated constant-velocity limitation and by the MM-TPMBM results. No visual-SLAM paper was found that evaluates IMM on people.
- An EKF with extent (centroid + covariance as an extended-object model) is effectively what the user has. RFS extended-object filters (GGIW-PMBM) are the formal generalisation, adding birth/death and data-association hypotheses.

### Gaps
- No primary paper was found that compares filtering against sliding-window smoothing for object states inside the same visual SLAM system.
- No retrieved visual SLAM paper uses an IMM or particle filter on person tracks together with ORB-SLAM-style BA. The pairing of IMM with RFS filters in a visual SLAM pipeline was also not found.

## 3. Decoupled vs coupled designs: do object estimates improve ego-pose?

### Takeaway
Evidence for camera benefit from coupling is **modest and mixed**. DynaSLAM II's joint BA is slightly better on average than ORB-SLAM2, but slightly worse than masking-only DynaSLAM. AirDOS gains clearly on the crowded synthetic Shibuya data but not on KITTI. The 2025 DynoSAM follow-up found that cutting the camera–object coupling (for speed) costs accuracy, which supports joint solving. Real-time systems that only *remove* dynamic features (CAOS-SLAM) report large localisation gains over other dynamic-vSLAM baselines.

### Cited Findings
- DynaSLAM II KITTI tracking mean ATE: ORB-SLAM2 2.33, DynaSLAM (masking only) 1.45, DynaSLAM II 1.54. On sequence 0020: ORB-SLAM2 16.80 vs DynaSLAM II 1.36. On sequence 0001, DynaSLAM II is worse (2.31 vs 1.95). Mean RPE_t 0.053 vs 0.055 for ORB-SLAM2. KITTI raw mean ATE: ORB-SLAM2 3.73, DynaSLAM 1.30, ClusterVO 1.53, DynaSLAM II 1.44. The abstract claims that tracking dynamic objects benefits camera tracking. — [DynaSLAM II](https://ar5iv.labs.arxiv.org/html/2010.07820)
- VDO-SLAM does not ablate object factors' effect on the camera. Its "Motion only vs Joint" comparison (joint optical-flow refinement) improves camera Er 0.0412° → 0.0365° and Et 0.0987 m → 0.0866 m (≈10%), and object Er 1.0179° → 0.7085° and Et 0.1853 → 0.1367 m (≈25%). Global batch refinement reduces object motion errors by up to 39% (translation) and 55% (rotation). On OMD, its camera error (Et 0.0112 m) is slightly worse than ClusterVO's (0.0066 m). — [VDO-SLAM](https://ar5iv.labs.arxiv.org/html/2005.11052)
- AirDOS, TartanAir Shibuya overall ATE with masks: AirDOS 0.1449 m vs ORB-SLAM 0.3044 and VDO-SLAM 0.3717. Without masks: 0.8379 vs 1.0226. On KITTI tracking the results are mixed (e.g. Train 19: 2.633 ORB-SLAM vs 2.760 AirDOS), because objects are distant and small. Simulated ablation: BA with static points only 23.351 cm vs full objective 23.227 cm. The text's claimed percentages (39.5% vs ORB-SLAM, 15.2% vs VDO-SLAM) do not match its own table (which implies ≈52% and ≈61%). — [AirDOS](https://ar5iv.labs.arxiv.org/html/2109.09903)
- DynoSAM camera ATE on KITTI: WCPE/WCME 0.11 m on one sequence vs DynaSLAM II 0.21 and VDO-SLAM 0.19, but MVO 0.05 is better. DynaSLAM II "produces marginally better results" on some KITTI sequences in ATE. On VIODE City Day Mid, WCPE ATE is 2.515 m vs ORB-SLAM3 0.217 m and DynaVINS 0.104 m, while WCPE RPE_t is 0.008 m vs DynaVINS 0.024 m. Object results: it reports a 91% (rotation) and 36% (translation) object-pose improvement over DynaSLAM II's reported numbers. — [DynoSAM](https://arxiv.org/html/2501.11893v3)
- The incremental DynoSAM follow-up partitions the problem into a static graph plus per-object graphs that see the camera only through a prior from the static graph. The authors say "information flow is unidirectional and prevents any useful dynamic object information propagating back". The partitioned version "is consistently worse than the jointly solved methods", which the authors read as "solving the Dynamic SLAM problem jointly leads to improved estimates". The largest ATE deviation is 0.19 m over trajectories of hundreds of metres. — [Online Dynamic SLAM with iSAM](https://arxiv.org/html/2509.08197)
- BodySLAM++ (IROS 2023, stereo + IMU, built on OKVIS2) jointly estimates camera and human states. It reports 12% better camera and 26% better human estimates than baselines, and a multi-person ATE of 0.0256 m vs OKVIS2 0.0301 m and ORB-SLAM3 0.0376 m. — [BodySLAM++ (arXiv 2309.01236)](https://arxiv.org/abs/2309.01236); [ATE figures via search snippet of BodySLAM++ PDF](https://arxiv.org/pdf/2309.01236)
- CAOS-SLAM (2026) estimates object velocity only to reject features. It reports up to 59% lower localisation error than state-of-the-art dynamic vSLAM in scenes with unknown dynamic objects. — [CAOS-SLAM](https://arxiv.org/abs/2610.26633)

### Inferences
- For camera accuracy, robust removal of dynamic features delivers most of the benefit. Coupling adds small gains, mainly when static features are scarce (a crowd filling the view, as in Shibuya) or when objects are near and well observed. For a people-tracking FYP, coupling is most defensible as a way to improve the *object* estimates, with the camera kept as is or treated as fixed.
- A practical compromise suggested by the iSAM follow-up: solve per-object problems with the camera pose fixed or given as a prior from ORB-SLAM3's local BA. This is cheap and parallel. The accuracy loss reported for that design is small.

### Gaps
- No ablation found of DynaSLAM II with vs without object terms on the camera trajectory on identical masks.
- The DynoSAM text read did not include a static-only vs full-graph camera ablation.

## 4. Handling non-rigid objects in the optimiser

### Takeaway
Classical dynamic SLAM back-ends assume rigid objects and treat people either as noise (Huber kernels, outlier removal) or qualitatively "work anyway". Explicit non-rigid treatments are (a) **part-wise rigid skeleton models** (AirDOS rigidity + motion factors on 14 keypoints), (b) **parametric body models** (SMPL) in joint human–camera optimisation (BodySLAM/BodySLAM++ real-time; SLAHMR, WHAM, TRAM offline), and (c) 2025–2026 learned feed-forward world-grounded human models (Human3R, TokCap) that report real-time rates on GPUs.

### Cited Findings
- DynaSLAM II notes that pedestrians, being non-rigid, are tracked less accurately than cars (KITTI 0017). — [DynaSLAM II](https://ar5iv.labs.arxiv.org/html/2010.07820)
- DynoSAM states it is designed for rigid bodies, and that non-rigid cases need "a more comprehensive approach". — [DynoSAM](https://arxiv.org/html/2501.11893v3)
- The 2025 incremental DynoSAM follow-up uses only rigid-body motion. On real indoor RealSense D415 sequences with people, it shows qualitatively that it "successfully estimates camera and object trajectories even with non-rigid motion". It uses a maximum of 100 features per object. — [Online Dynamic SLAM with iSAM](https://arxiv.org/html/2509.08197)
- AirDOS models each human with 14 AlphaPose keypoints triangulated from stereo, and uses rigidity factors (constant segment length) and per-part motion factors. Factors with large rigidity or motion error are removed RANSAC-style. Solver: LM in modified g2o. Runtime: 53.54 ms to converge with the full objective vs 39.22 ms for reprojection only (4.79 vs 4.02 ms per iteration). — [AirDOS](https://ar5iv.labs.arxiv.org/html/2109.09903)
- BodySLAM (2022, monocular) describes AirDOS as the closest related work, noting that it uses a simple skeleton rigidity model aimed at camera tracking and that it requires stereo. — [BodySLAM (arXiv 2205.02301)](https://arxiv.org/pdf/2205.02301)
- BodySLAM++ (IROS 2023) extends OKVIS2 to estimate human states with camera and IMU in a tightly coupled way. It runs in real time at 15+ fps on an Intel i7 CPU. — [BodySLAM++](https://arxiv.org/abs/2309.01236)
- SLAHMR (Ye et al., CVPR 2023) is optimisation-based and uses human-motion priors with relative camera estimates to resolve scale. A later ICCV 2025 paper calls such optimisation methods time-consuming. WHAM (CVPR 2024) learns the global trajectory from motion context and camera angular velocity. TRAM (ECCV 2024) takes metric scale from the scene background by aligning SLAM depth to predicted metric depth. It requires a known focal length and does not jointly optimise camera and human. EMDB global-trajectory errors as reported in TRAM: SLAHMR 326.9/776.1, WHAM(DROID) 133.3/343.9, TRAM 76.4/222.4. — [TRAM (ECCV 2024)](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01796.pdf); [WHAM (arXiv 2312.07531)](https://arxiv.org/pdf/2312.07531); [SLAHMR (arXiv 2302.12827)](https://arxiv.org/pdf/2302.12827); [Humans as Checkerboards (ICCV 2025)](https://openaccess.thecvf.com/content/ICCV2025/papers/Yang_Humans_as_Checkerboards_Calibrating_Camera_Motion_Scale_for_World-Coordinate_Human_ICCV_2025_paper.pdf)
- Human3R (ICLR 2026) reconstructs multiple SMPL-X humans, the scene and camera poses in one stage at about 15 FPS on an RTX 4090 with 8 GB memory. — [Human3R (arXiv 2510.06219)](https://arxiv.org/pdf/2510.06219)
- TokCap (arXiv, Dec 2026) reports about 52 FPS end-to-end on an RTX 4090 for monocular, world-grounded SMPL motion capture. It uses causal metric visual odometry plus image-alignment and foot-contact updates. — [TokCap (arXiv 2612.19271)](https://arxiv.org/html/2612.19271)
- OnlineHMR (arXiv Mar 2026) combines camera-space SMPL with incremental SLAM and metric-scale conversion for online world-grounded meshes. GravHMR (arXiv Nov 2026) couples SLAM and human mesh recovery in a gravity-aligned frame, at about 10 s per sequence (not real-time). — [OnlineHMR](https://tsukasane.github.io/Video-OnlineHMR/); [GravHMR (arXiv 2611.29614)](https://arxiv.org/pdf/2611.29614)

### Inferences
- For whole-person tracking (centroid + extent), a rigid-body SE(3) model is over-parameterised: rotation of a walking person is weakly observed and changes with limb motion. A centroid (or pelvis) translation with a velocity prior, plus an extent covariance, is closer to what can be observed. A robust kernel on per-feature residuals absorbs limb motion. The user's Gaussian state already follows this "centroid + extent" design.
- A middle ground between centroid and SMPL is a skeleton keypoint model (AirDOS-style rigidity factors on 2D/3D keypoints from a pose network). It needs a pose detector, which is person-specific (not class-agnostic).
- Deformation-graph optimisation (DynamicFusion-style) targets dense RGB-D surface reconstruction and is typically GPU-bound. No retrieved source pairs it with sparse ORB-style SLAM in real time.

### Gaps
- DynamicFusion / deformation-graph back-ends, RigidFusion, and learned human motion priors in SLAM (e.g. HuMoR-style priors inside factor graphs) were not retrieved in this pass.
- The BodySLAM / BodySLAM++ factor definitions (SMPL parameters, motion prior form, window size) were not read in full text.

## 5. Monocular-specific issues: scale, observability, priors, IMU

### Takeaway
In monocular SLAM, object motion is unobservable up to a scale coupled to the object's depth. Systems resolve this with single-view depth (MOTSLAM), 3D box/cuboid size priors (CubeSLAM-style, DynaSLAM II's class dimension prior), human body priors (SLAHMR, BodySLAM), metric-depth alignment (TRAM), foot contact or gravity (TokCap, GravHMR), or an IMU (BodySLAM++). Most rigid-object back-ends (DynaSLAM II, VDO-SLAM, DynoSAM, AirDOS) simply require stereo or RGB-D.

### Cited Findings
- DynaSLAM II supports only stereo and RGB-D, and lists monocular operation as future work. — [DynaSLAM II](https://ar5iv.labs.arxiv.org/html/2010.07820)
- VDO-SLAM's factors use 3D point measurements from depth. The incremental DynoSAM follow-up assumes RGB-D surface measurements (D415 in real tests). AirDOS is stereo. — [VDO-SLAM](https://ar5iv.labs.arxiv.org/html/2005.11052); [Online Dynamic SLAM with iSAM](https://arxiv.org/html/2509.08197); [AirDOS](https://ar5iv.labs.arxiv.org/html/2109.09903)
- MOTSLAM tackles monocular dynamic SLAM using single-view depth estimation and 2D/3D box MOT to initialise objects. — [MOTSLAM](https://arxiv.org/pdf/2210.02038)
- Monocular SLAM recovers camera trajectory only up to scale. TRAM fixes scale by robustly aligning SLAM depth with predicted metric depth. SLAHMR uses human motion priors. WHAM learns the global trajectory from motion context and camera angular velocity. — [TRAM](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01796.pdf); [WHAM](https://arxiv.org/pdf/2312.07531)
- "Humans as Checkerboards" (ICCV 2025) proposes calibrating camera motion scale from humans for world-coordinate human reconstruction. — [ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Yang_Humans_as_Checkerboards_Calibrating_Camera_Motion_Scale_for_World-Coordinate_Human_ICCV_2025_paper.pdf)
- BodySLAM++ uses stereo + IMU and reports real-time joint human and camera tracking. — [BodySLAM++](https://arxiv.org/abs/2309.01236)

### Inferences
- With monocular-inertial ORB-SLAM3, the IMU gives metric camera scale. However, an object's depth along the ray is still unobservable from bearings alone, unless the object is observed while the camera translates *and* the object's motion is constrained (constant velocity over a window) or a size/ground-contact prior is used. The user's memory notes already found that size and ground-contact priors give usable person range (a ground-contact error of about 6.6% at 3–6 m). Ground contact on a known floor plane is the most direct monocular constraint for walking people.
- In factor-graph form, the monocular person state could use a bearing (reprojection) factor on the centroid or feet point, a ground-plane factor (foot height = floor), a height prior factor, and a constant-velocity factor. This is a sparse, small per-person problem, cheap to solve independently of ORB-SLAM3's BA.

### Gaps
- Exact CubeSLAM monocular cuboid factors and their scale handling were not retrieved.
- No paper was found that quantifies observability of object trajectories under monocular-inertial SLAM for people specifically.

## 6. Real-time engineering: windows, marginalisation, solvers, runtimes

### Takeaway
Reported real-time rates are 5–12 fps for feature-based dynamic BA systems (VDO-SLAM, DynaSLAM II, excluding segmentation), 15+ fps for BodySLAM++ on CPU, and up to 30 fps for feature-rejection systems (CAOS-SLAM). The DynoSAM batch back-end is far from real-time (tens of seconds to minutes). Its iSAM2-based partitioned successor reaches 1–5 Hz back-end updates. Per-object independent optimisation and short temporal windows (DynaSLAM II's 2 s tail, VDO-SLAM's 20 frames) are the common tricks.

### Cited Findings
- DynaSLAM II: ORB-SLAM2 covisibility-based local BA. When an object triggers the keyframe, it optimises object pose, velocity and camera along "a temporal tail of 2 seconds". Runtime on KITTI 0003/0020: tracking 80.10/94.56 ms, local BA 61.37/65.03 ms, box BA 0.07/0.60 ms. This gives 10–12 fps, excluding segmentation; hardware was not stated. — [DynaSLAM II](https://ar5iv.labs.arxiv.org/html/2010.07820)
- VDO-SLAM: local sliding window n_w = 20 frames optimising only camera and static structure, plus a global batch over all frames at the end (only points tracked more than 3 times enter). LM in modified g2o. On an Intel i7 2.6 GHz laptop it runs at 5–8 fps depending on object count. KITTI timings: camera pose 52.7 ms, object tracking 8.3 ms per object, object motion estimation 22.9 ms per object, local BA 18.3 ms. — [VDO-SLAM](https://ar5iv.labs.arxiv.org/html/2005.11052)
- DynoSAM: GTSAM 4.2 with LM, full batch by default, per-object motion estimation in separate threads. Feature tracking takes < 50 ms, motion estimation about 100 ms, object motion refinement about 250 ms per object, full batch 80–700 s, and a window of 20 about 16 s. Sliding-window accuracy is equal or slightly better than batch (KITTI 00 ME_r 1.039° vs 1.11°). — [DynoSAM](https://arxiv.org/html/2501.11893v3)
- Incremental DynoSAM (2025): one iSAM2 instance for the static graph plus one per object. Object graphs are conditioned on the camera via a prior, updated when fluid relinearisation flags significant change, and solved in parallel. It reports a 5× speed-up vs incremental baseline. On KITTI 00 the average iSAM2 update is 247 ms (Parallel-Hybrid) vs 601 ms (iHybrid). Real-world updates take < 150 ms at 1–5 Hz on an i9-9900. iHybrid still fails on long, many-object sequences (KITTI 18 and 20). — [Online Dynamic SLAM with iSAM](https://arxiv.org/html/2509.08197)
- AirDOS: local BA over dynamic objects in a covisibility graph, run every frame, at about 54 ms to converge with the full objective. — [AirDOS](https://ar5iv.labs.arxiv.org/html/2109.09903)
- BodySLAM++: 15+ fps on an Intel i7 CPU. Human3R: about 15 FPS on an RTX 4090. TokCap: about 52 FPS on an RTX 4090. CAOS-SLAM: median 30 FPS on a laptop. — [BodySLAM++](https://arxiv.org/abs/2309.01236); [Human3R](https://arxiv.org/pdf/2510.06219); [TokCap](https://arxiv.org/html/2612.19271); [CAOS-SLAM](https://arxiv.org/abs/2610.26633)

### Inferences
- For ORB-SLAM3 + g2o, the lowest-risk real-time design is: keep ORB-SLAM3's local BA unchanged, and run a small per-person optimiser (or filter) on its own thread. It would take a short window of person observations (≈1–2 s, matching DynaSLAM II's tail) with camera poses fixed from tracking or local BA. This mirrors the Parallel-Hybrid design, which costs little accuracy, and avoids altering upstream core code (consistent with the project's localisation rule).
- Feeding person states back into the camera BA is most likely to help only when people dominate the view. The evidence above suggests the gain is small and comes with heavy engineering (marginalisation of object states, larger cliques).

### Gaps
- Marginalisation strategies for object states in sliding windows (Schur complement, dropping old object poses) were not described in the sources read.
- Segmentation and detection runtime is excluded in DynaSLAM II and not separated in most other reports. No uniform hardware is used across papers, so fps figures are not directly comparable.
