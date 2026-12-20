# Evaluation metrics, benchmarks and datasets for dynamic-object SLAM and object tracking within SLAM

Notes compiled 2026-12-18. Confidence markers used below:
- Items with a plain source link were read from that source this session.
- Items marked **[bg]** are standard definitions from the cited original paper, written from background
  knowledge because the full text could not be extracted this session (PDF text extraction failed for
  several papers). The cited paper is the right place to verify them; treat exact constants as to-be-checked.

## 1. Ego-motion metrics (ATE, RPE, KITTI t_rel/r_rel), alignment, tools, and how dynamic-scene papers report them

### Takeaway
ATE (RMSE of translational error after a rigid or similarity alignment) and RPE (error of relative motion over a fixed delta) are the universal camera metrics; for monocular runs Sim(3) alignment is required, for VI runs SE(3) (or 4-DoF position+yaw) is the principled choice. The alignment type, delta, delta unit, timestamp-association tolerance and the tool must be stated, because each changes the number.

### Cited Findings
- evo defines APE as "Absolute pose error, often used as absolute trajectory error": poses at corresponding timestamps are compared directly using a chosen pose relation, then statistics are computed over the trajectory — [evo wiki: Metrics](https://github.com/MichaelGrupp/evo/wiki/Metrics)
- evo RPE compares relative motions ("pose deltas") and indicates local accuracy/drift; pairs are consecutive by default, `--all_pairs` uses overlapping pairs; example `evo_rpe tum ref.txt est.txt --pose_relation angle_deg --delta 1 --delta_unit m` — [evo wiki: Metrics](https://github.com/MichaelGrupp/evo/wiki/Metrics)
- evo alignment options: `-a` = SE(3) Umeyama; `-as` = Sim(3) Umeyama (rotation, translation, scale); `-s` = scale only; `--align_origin` (since v1.5.0) aligns only the first pose, "not based on the Umeyama algorithm", suited to drift/loop-closure evaluation. The wiki states Sim(3) or scale alignment is usually needed for monocular SLAM because of arbitrary scale — [evo wiki: Metrics](https://github.com/MichaelGrupp/evo/wiki/Metrics)
- TUM `evaluate_ate.py`: associates poses by timestamp (`--max_difference` default 0.02 s), aligns with an SVD-based closed form, prints RMSE of absolute translational error in metres by default; `--scale` defaults to 1.0 (i.e. no scale estimation unless supplied) — [TUM RGB-D tools](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/tools)
- TUM `evaluate_rpe.py`: "computes the error in the relative motion between pairs of timestamps", suited to "drift per second"; by default compares all pairs (downsampled to `--max_pairs` 10000); `--fixed_delta` with `--delta` (default 1.0) and `--delta_unit` in {s, m, rad, f}, default s; prints mean translational error by default (note: mean, while ATE prints RMSE) — [TUM RGB-D tools](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/tools)
- **[bg]** Sturm et al. (IROS 2012) definitions: RPE_i = (Q_i^-1 Q_{i+Δ})^-1 (P_i^-1 P_{i+Δ}); ATE_i = Q_i^-1 S P_i with S the least-squares rigid alignment (Horn); both reported as RMSE of the translational component. Recommended Δ = 1 s for real-time-ish drift — [Sturm et al. 2012, TUM RGB-D benchmark paper](https://cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf)
- DynoSAM (2025) reports camera and object pose accuracy with ATE and RPE "following Sturm et al.", ATE = RMSE(trans(M_gt,k^-1 M_k)), with translation and rotation reported separately as RMSE (E_t = RMSE of translation norm, E_r = RMSE of rotation angle); all metrics implemented on top of evo; camera and GT origins aligned with Umeyama — [DynoSAM, arXiv 2501.11893](https://arxiv.org/html/2501.11893v3)
- **[bg]** rpg_trajectory_evaluation (Zhang & Scaramuzza, IROS 2018): supports alignment types `sim3` (monocular), `se3` (stereo/RGB-D), `posyaw` (4-DoF, for visual-inertial because roll/pitch are observable via gravity) and `none`; relative error is computed over sub-trajectories of several lengths (default ~10/20/30/40/50 % of total length) and reported as boxplots; also supports Monte-Carlo multiple runs — [rpg_trajectory_evaluation](https://github.com/uzh-rpg/rpg_trajectory_evaluation); [Zhang & Scaramuzza 2018 paper](https://rpg.ifi.uzh.ch/docs/IROS18_Zhang.pdf)
- **[bg]** KITTI odometry metric (devkit): for every start frame (step 10 frames) and segment length in {100,200,...,800} m, compute relative pose error over that segment; t_rel = mean translational error as % of segment length, r_rel = mean rotational error in deg/m (often quoted as deg/100 m) — [KITTI odometry benchmark](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)
- Bonn RGB-D Dynamic: camera GT from OptiTrack Prime 13 in TUM format; trajectory error "can be computed with the same Python tools as the TUM RGB-D dataset"; also provides a Leica BLK360 static-scene point cloud and `compute_global_transformation.py` to align reconstructions to it (enables reconstruction-accuracy metrics) — [Bonn RGB-D Dynamic](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/)
- OpenLORIS-Scene: GT from OptiTrack (office scene) and offline Hokuyo LiDAR SLAM (other scenes); benchmark tools in `openloris-scene-tools` — [OpenLORIS-Scene](https://lifelong-robotic-vision.github.io/dataset/scene.html). The paper states its metrics evaluate "robustness and accuracy" separately — [Shi et al., ICRA 2020, arXiv 1911.05603](https://arxiv.org/abs/1911.05603)
- **[bg]** OpenLORIS robustness metric is a correct rate (CR): fraction of time with a pose estimate whose error is under an ATE (and orientation) threshold; accuracy reported only on "correct" poses — [Shi et al. 2020](https://arxiv.org/abs/1911.05603) (thresholds not verified this session)

### Inferences
- For the user's monocular runs on TUM walking_xyz / OpenLORIS: report ATE RMSE with Sim(3) Umeyama (`evo_ape tum gt est -as`), and RPE with an explicit delta (e.g. `--delta 1 --delta_unit s` or frames) after Sim(3) scaling; for monocular-inertial runs report SE(3) (`-a`) and optionally 4-DoF posyaw via rpg tool; for RGB-D report SE(3). State the timestamp tolerance.
- Because the TUM ATE script prints RMSE while RPE prints mean by default, mixing tools can silently mix statistics; always state RMSE vs mean.
- Dynamic SLAM papers that evaluate on TUM walking_* commonly also report "tracking loss"/failure; a CR-style metric (OpenLORIS) or "percentage of frames tracked" should accompany ATE because ATE over only tracked frames rewards systems that drop frames.
- For a person-tracking system, ATE on dynamic sequences mainly measures whether dynamic features were excluded; it does not measure object-tracking quality.

### Gaps
- Exact OpenLORIS CR thresholds and the ORE definition were not read (abstract page only).
- No single primary source this session confirmed that dynamic-SLAM papers standardise on Sim(3) for monocular TUM; this is common practice (ORB-SLAM3 paper does so) but not verified here.

## 2. Object-motion / object-pose metrics used in dynamic SLAM (VDO-SLAM, DynoSAM, DynaSLAM II, ClusterVO)

### Takeaway
Object-level SLAM papers mostly evaluate rigid SE(3) object motion with a motion error expressed in a ground-truth object frame (frame-agnostic), plus object RPE; object ATE is avoided because it depends on camera ATE and arbitrary object-frame conventions. None of these metrics is defined for non-rigid people; people are only evaluated as camera-GT-only distractors (TartanAir Shibuya) in these systems.

### Cited Findings
- DynoSAM object motion error (Eq. 34–35): ME_k = (H^{L_gt,k-1}_{gt,k})^-1 · H^{L_gt,k-1}_k, where an estimated world-frame motion is expressed in the GT object frame: H^{L_gt,k-1}_k = (L^W_gt,k-1)^-1 · H^W_k · L^W_gt,k-1. Evaluating "all motions in the ground truth object frame as a local object frame that is common to all systems" makes the metric independent of each system's object frame. Reported as RMSE of translation and rotation, averaged per sequence, only for objects observed for a minimum number of consecutive frames — [DynoSAM](https://arxiv.org/html/2501.11893v3)
- DynoSAM does **not** compute object ATE because ATE "greatly depends on the ATE of the camera and how the object frame is defined for each system"; it reports object RPE_k = (M_gt,k-1^-1 M_gt,k)^-1 (M_k-1^-1 M_k) with M = L^W_k and notes it is frame-dependent; each object trajectory is started from the first GT object pose to fix a common frame — [DynoSAM](https://arxiv.org/html/2501.11893v3)
- DynoSAM datasets: KITTI tracking (processed with per-object per-frame GT), OMD (Vicon GT for camera and all objects; swinging_4_unconstrained has swinging cubes and a hand-held camera), Outdoor Cluster (simulated; GT quaternion order is [qw,qx,qy,qz] contrary to the website), TartanAir Shibuya (camera GT only, >30 moving humans), VIODE (camera GT only, IMU). Inputs: RGB, YOLOv8 instance segmentation, RAFT dense flow, dense depth — [DynoSAM](https://arxiv.org/html/2501.11893v3)
- DynoSAM comparison notes: VDO-SLAM is the only open-source baseline; DynaSLAM II reports object pose errors only for selected objects and camera pose only on KITTI; ClusterSLAM reports accumulated averages — i.e. cross-paper object numbers are not directly comparable — [DynoSAM](https://arxiv.org/html/2501.11893v3)
- VDO-SLAM estimates SE(3) motion of rigid objects without shape priors and extracts linear velocity from it — [VDO-SLAM, arXiv 2005.11052](https://arxiv.org/abs/2005.11052)
- **[bg]** VDO-SLAM metrics: object motion error E = (H_gt)^-1 H (translation in m, rotation in deg, averaged over objects/frames), and object speed error as the relative or absolute difference between estimated and GT linear speed of the object's centroid; datasets Oxford Multimotion and KITTI tracking — [VDO-SLAM](https://arxiv.org/abs/2005.11052)
- **[bg]** DynaSLAM II (Bescos et al., RA-L 2021) reports per-object trajectory errors on KITTI tracking with objects' bounding-box-derived GT poses, and notes that its object frame is defined at the first observation, so it aligns object trajectories before computing error — [DynaSLAM II, arXiv 2010.07820](https://arxiv.org/abs/2010.07820)

### Inferences
- For non-rigid people there is no SE(3) motion; the transferable part is the *idea*: evaluate a frame-independent quantity. For people, the natural analogues are (a) centroid / root-joint position error in the world frame after camera-trajectory alignment, (b) velocity error, and (c) for body models, W-MPJPE / WA-MPJPE (Section 5). The user's Gaussian state (position/velocity) maps to (a)/(b).
- The camera-to-world alignment used for the camera ATE must also be applied to object positions; otherwise object error absorbs camera error. With monocular Sim(3) alignment, object positions must also be scaled by the same s.
- Reporting both "object error given GT camera" and "object error with estimated camera" separates tracking quality from ego-motion quality.

### Gaps
- VDO-SLAM and DynaSLAM II full texts could not be extracted this session (PDF extraction unavailable), so exact formulas, speed-error definition (relative % vs absolute m/s) and DynaSLAM II's alignment procedure are not verified.
- ClusterVO's evaluation protocol was not reached.
- I found no dynamic-SLAM paper in this session defining a pose/motion metric for deformable objects.

## 3. Multi-object tracking metrics (CLEAR MOT, Identity, HOTA, AMOTA/sAMOTA, TETA, OWTA, Track-mAP, J&F)

### Takeaway
For identity preservation, AssA (HOTA) and IDF1 are the measures to report, with IDSW as a diagnostic count; HOTA = sqrt(DetA·AssA) was introduced because MOTA overweights detection and IDF1 overweights association. For class-agnostic/open-world tracking, OWTA (recall-only, for incomplete GT) and TETA (class-decoupled) exist; for mask-based segment-and-track, HOTA on masks or J&F.

### Cited Findings
- HOTA paper (Luiten, Osep, Dendorfer, Torr, Geiger, Leal-Taixé, Leibe; IJCV 2020): "Previous metrics overemphasize the importance of either detection or association"; HOTA unifies detection, association and localisation and decomposes into sub-metrics for five basic error types; scores align better with human judgement on MOTChallenge — [arXiv 2009.07736](https://arxiv.org/abs/2009.07736)
- HOTA implementation (TrackEval `hota.py`):
  - alphas = `np.arange(0.05, 0.99, 0.05)` (19 thresholds 0.05..0.95); HOTA is averaged over alpha.
  - Per alpha and frame: TP = matches with similarity ≥ α; FN = |GT_t| − TP; FP = |Tr_t| − TP.
  - DetA = TP / (TP + FN + FP).
  - For each matched pair (gt id, tracker id) with TPA count c over the whole video: A = TPA / (|gt id dets| + |tr id dets| − TPA); AssA = Σ_TP A / |TP|. AssRe = TPA/|gt id dets|, AssPr = TPA/|tr id dets| averaged the same way.
  - LocA = mean similarity over TPs; HOTA_α = sqrt(DetA_α · AssA_α); HOTA(0), LocA(0) are values at the lowest alpha.
  - Matching per frame uses Hungarian on (global alignment score × similarity), so matches that are consistent over the whole video are preferred.
  — [TrackEval hota.py](https://raw.githubusercontent.com/JonathonLuiten/TrackEval/master/trackeval/metrics/hota.py)
- TrackEval implements HOTA family (HOTA, DetA, AssA, LocA, DetPr, DetRe, AssPr, AssRe — "Recommended tracking metric"), CLEARMOT (MOTA, MOTP, MT, ML, Frag, ...), Identity (IDF1, IDP, IDR), VACE (ATA, SFDA), Track mAP ("Requires confidence scores"), J&F ("Only for Seg Masks"), ID Euclidean; benchmarks include MOTChallenge, KITTI tracking, KITTI-MOTS/MOTS-Challenge, BDD-100k, TAO, TAO-OW (open world), DAVIS, YouTube-VIS, BURST (incl. open-world subsets), PersonPath22, RobMOTS. For own data, the README recommends converting to MOTChallenge format; use `--DO_PREPROC False` unless removing distractor classes — [TrackEval](https://github.com/JonathonLuiten/TrackEval)
- **[bg]** CLEAR MOT (Bernardin & Stiefelhagen, EURASIP JIVP 2008): MOTA = 1 − Σ_t(FN_t + FP_t + IDSW_t) / Σ_t GT_t (range (−∞, 1]); MOTP = Σ_{i,t} d_{i,t} / Σ_t c_t (average distance or, in MOTChallenge, average IoU/overlap of matched pairs). Matching is per frame with a threshold (IoU ≥ 0.5 in MOTChallenge), keeping previous-frame correspondences when still valid; IDSW counted when a GT's matched tracker ID changes — [Bernardin & Stiefelhagen 2008](https://link.springer.com/article/10.1155/2008/246309)
- **[bg]** MT/ML/Frag (Li, Huang & Nevatia 2009, used in MOTChallenge): MT = GT trajectories covered ≥ 80 % of their lifespan, ML ≤ 20 %, Frag = number of times a GT trajectory's coverage is interrupted — [MOTChallenge evaluation (Dendorfer et al. IJCV 2021)](https://arxiv.org/abs/2010.07548)
- **[bg]** Identity metrics (Ristani et al., ECCV-W 2016): a single global bijective matching between GT and tracker trajectories maximising identity-true-positives; IDP = IDTP/(IDTP+IDFP), IDR = IDTP/(IDTP+IDFN), IDF1 = 2·IDTP/(2·IDTP + IDFP + IDFN) — [Ristani et al., arXiv 1609.01775](https://arxiv.org/abs/1609.01775)
- **[bg]** HOTA paper's critiques: MOTA's association term (IDSW) counts only the frame of the switch, so detection dominates and long-term identity errors are barely penalised; IDF1's global one-to-one trajectory matching can decrease when detection improves and is dominated by association; MOTA is not symmetric (FP vs FN). Both use a single fixed threshold, so localisation is ignored — [HOTA](https://arxiv.org/abs/2009.07736)
- AB3DMOT (Weng et al., IROS 2020): argues KITTI evaluates MOT in 2D and that standardised 3D MOT tools were missing; proposes a 3D MOT evaluation tool and "three new metrics"; reports 207.4 FPS on KITTI (hardware not stated on abstract page) — [arXiv 2008.08063](https://arxiv.org/abs/2008.08063)
- **[bg]** AMOTA/AMOTP/sAMOTA: MOTA depends on a detection-confidence threshold; AB3DMOT integrates over L = 40 recall values r: sMOTA_r = max(0, 1 − (IDS_r + FP_r + FN_r − (1 − r)·num_gt) / (r·num_gt)), sAMOTA = mean over r; AMOTA = mean over r of MOTA_r computed similarly without the rescaling. nuScenes adopted AMOTA (MOTAR variant, center-distance matching at 2 m) as its primary 3D tracking metric — [AB3DMOT](https://arxiv.org/abs/2008.08063); [nuScenes tracking task](https://www.nuscenes.org/tracking)
- TETA (Li, Danelljan, Ding, Huang, Yu; ECCV 2022) decomposes tracking into localisation, association and classification, "disentangling classification from tracking", and handles incomplete annotations in large-vocabulary datasets; critique: per-class MOT metrics assume near-perfect classification — [arXiv 2207.12978](https://arxiv.org/abs/2207.12978)
- **[bg]** TETA = (LocA + AssocA + ClsA)/3; uses class-agnostic matching and "local cluster evaluation" (only predictions near a GT box are evaluated) so unannotated objects are not counted as FPs — [TETA](https://arxiv.org/abs/2207.12978)
- OWTA / TAO-OW (Liu, Zulfikar, Luiten, Dave, Ramanan, Leibe, Osep, Leal-Taixé; CVPR 2022 oral): open-world benchmark for known and unknown object tracking — [arXiv 2104.11221](https://arxiv.org/abs/2104.11221); TrackEval contains the official TAO-OW evaluation — [TrackEval](https://github.com/JonathonLuiten/TrackEval)
- **[bg]** OWTA = sqrt(DetRe · AssA), averaged over α like HOTA; precision/FP are dropped because open-world GT is incomplete, so unlabelled-but-real objects would be wrongly counted as FPs — [OWTA paper](https://arxiv.org/abs/2104.11221)
- **[bg]** J&F (DAVIS, Perazzi et al. CVPR 2016): J = mask IoU (region similarity), F = boundary F-measure between contour pixels; J&F = mean of the two; used for video object segmentation (one or few objects given in frame 1), not multi-object identity — [DAVIS](https://davischallenge.org/)
- **[bg]** MOTS metrics (Voigtlaender et al. CVPR 2019): MOTSA and sMOTSA (soft, mask-IoU-weighted TP) for mask-based tracking on KITTI-MOTS/MOTSChallenge; HOTA on masks is now the official KITTI-MOTS metric via TrackEval — [MOTS](https://arxiv.org/abs/1902.03604)

### Inferences
- Best identity-preservation measures: AssA (and AssRe/AssPr, which separately capture ID fragmentation — one person split into many tracks lowers AssRe — and ID merging — one track covering several people lowers AssPr) and IDF1. IDSW alone is misleading: a tracker that creates a fresh ID every frame after occlusion can get few "switches" in some implementations while being useless; MT/ML/Frag complement it.
- The user's current diagnostics (track count 43→8, "wrong re-matches") correspond conceptually to AssRe (fragmentation) and AssPr (wrong merges); computing HOTA/AssA/IDF1 on annotated boxes would make these comparable to literature.
- For class-agnostic tracking with people-only GT, OWTA-style recall-only scoring avoids penalising correct tracks of unannotated movers; alternatively restrict to "person" and report HOTA.
- Similarity for HOTA can be 2D box IoU, mask IoU, or (in principle) a 3D distance-based similarity, so world-frame person tracking could be scored with a distance-to-similarity mapping (e.g. max(0, 1 − d/d_max)); this is a design choice to be declared, not a standard.

### Gaps
- Exact OWTA and TETA formulas and constants were not verified from full text this session.
- "ID Euclidean" in TrackEval was not looked up.

## 4. Tools and ground-truth requirements per metric

### Takeaway
evo (or TUM scripts / rpg tool) needs only a GT camera trajectory with timestamps; TrackEval/py-motmetrics need per-frame object boxes or masks with persistent IDs (and confidence scores for Track-mAP/AMOTA); object-motion metrics need per-frame 6-DoF object poses (rigid) or 3D positions/body models (people).

### Cited Findings
- evo: APE/RPE with SE(3), Sim(3), scale-only and origin alignment — [evo wiki](https://github.com/MichaelGrupp/evo/wiki/Metrics)
- TUM scripts: timestamp association with max difference 0.02 s; ATE/RPE — [TUM tools](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/tools)
- TrackEval: HOTA, CLEAR, Identity, VACE, Track mAP (needs confidence scores), J&F (masks only); recommends converting custom data to MOTChallenge format — [TrackEval](https://github.com/JonathonLuiten/TrackEval)
- DynoSAM's evaluation framework is open source and built on evo — [DynoSAM](https://arxiv.org/html/2501.11893v3)
- **[bg]** py-motmetrics implements CLEAR MOT and identity metrics (MOTA, MOTP, IDF1, IDSW, MT/ML, Frag) with arbitrary distance matrices (IoU or Euclidean), which makes it convenient for 3D/world-frame point tracking — [py-motmetrics](https://github.com/cheind/py-motmetrics)

### Inferences
- Annotation requirements summary:
  - ATE/RPE: GT camera poses + timestamps.
  - MOTA/IDF1/HOTA (2D): per-frame boxes (x,y,w,h) + track IDs for every visible target in the evaluated class; missing annotations become FPs (except OWTA/TETA).
  - Mask HOTA / J&F / sMOTSA: per-frame instance masks + IDs.
  - AMOTA/sAMOTA/Track-mAP: tracker outputs must carry confidence scores.
  - Object motion error (VDO-SLAM/DynoSAM): per-frame object 6-DoF poses in world frame.
  - Person world-position/velocity error: per-frame 3D person position (mocap marker, or SMPL root) in the camera GT frame.
- For TUM walking_xyz/OpenLORIS (no person annotations), producing MOTChallenge-format person tracks with SAM2/YOLO-assisted labelling plus manual ID correction is the cheapest route to HOTA/IDF1; this GT must be released with the experiment for reproducibility.

### Gaps
- py-motmetrics README was not fetched this session.

## 5. Datasets for evaluating (non-rigid) person tracking within SLAM: what annotations each actually provides

### Takeaway
No widely used dataset combines a real moving camera with mocap camera GT and per-frame person tracking IDs in indoor SLAM settings. TUM RGB-D dynamic, Bonn and OpenLORIS give camera GT only; MOT17/20 give person boxes+IDs but no camera GT; KITTI tracking/KITTI-MOTS give both (vehicle-mounted, outdoor); 3DPW and EMDB give moving-camera poses plus SMPL bodies but are human-pose datasets.

### Cited Findings
- Bonn RGB-D Dynamic: 24 dynamic sequences (people manipulating boxes, playing with balloons, crowds, person_tracking, synchronous...) + 2 static; OptiTrack camera GT; static-scene laser scan; **no person annotations or body markers mentioned** (mocap markers used only for sensor-to-marker calibration) — [Bonn RGB-D Dynamic](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/)
- OpenLORIS-Scene: RealSense D435i (RGB, depth, IMU), T265, wheel odometry, LiDAR; GT from OptiTrack (office) or LiDAR SLAM; **no object or person annotations described** — [OpenLORIS-Scene](https://lifelong-robotic-vision.github.io/dataset/scene.html)
- TartanAir Shibuya: synthetic, camera GT only, >30 moving humans; VIODE: camera GT only with IMU — [DynoSAM](https://arxiv.org/html/2501.11893v3)
- OMD: Vicon GT for camera and all (rigid cube) objects; KITTI tracking: per-object per-frame GT (processed) — [DynoSAM](https://arxiv.org/html/2501.11893v3)
- 3DPW: 60 sequences from a moving phone camera with body-worn IMUs; provides per-frame camera poses, 2D pose annotations and 3D SMPL poses produced by the authors' VIP optimisation (jointly optimising SMPL pose, camera pose and heading drift); validated at 26 mm on TotalCapture. GT is an optimisation output, not marker mocap — [3DPW site](https://virtualhumans.mpi-inf.mpg.de/3DPW/); [von Marcard et al. ECCV 2018](https://virtualhumans.mpi-inf.mpg.de/papers/vonmarcardECCV18/vonmarcardECCV18.pdf)
- EMDB (Kaufmann et al., ICCV 2023): global 3D human pose and camera trajectory from a mobile (iPhone) camera with electromagnetic body sensors; ~81 sequences / 58 min / 10 participants per a citing paper; official subsets EMDB1 (pose) and EMDB2 (global trajectories) evaluated with world-frame metrics such as W-MPJPE (no alignment, includes drift), WA-MPJPE, and RTE (%) — [EMDB ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Kaufmann_EMDB_The_Electromagnetic_Database_of_Global_3D_Human_Pose_and_ICCV_2023_paper.pdf); [FRAME paper using EMDB](https://ar5iv.labs.arxiv.org/html/2503.23094) (secondary source for the counts)
- EgoBody (ECCV 2022): egocentric HoloLens2 capture of an interactee with body shape/motion GT — [EgoBody ECCV 2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136660176.pdf)
- **[bg]** TUM RGB-D fr3 dynamic sequences (sitting_{static,xyz,halfsphere,rpy}, walking_{static,xyz,halfsphere,rpy}): mocap camera GT only; no person boxes/masks/poses — [TUM RGB-D dataset](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)
- **[bg]** MOT17/MOT20: person boxes with IDs (MOT17 also includes static/moving-camera mix; several MOT17 sequences are hand-held or vehicle-mounted moving cameras); no camera trajectory GT; MOT20 is static-camera crowds — [MOTChallenge](https://motchallenge.net/)
- **[bg]** KITTI tracking: 2D and 3D boxes with IDs for cars and pedestrians/cyclists, plus OXTS GPS/IMU ego-poses; KITTI-MOTS adds instance masks for cars and pedestrians — [KITTI tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php); [KITTI-MOTS](https://www.vision.rwth-aachen.de/page/mots)
- **[bg]** Virtual KITTI 2: synthetic, provides camera poses, per-object 3D poses/boxes, instance masks, depth and optical flow (vehicles only) — [Virtual KITTI 2](https://europe.naverlabs.com/research/computer-vision/proxy-virtual-worlds-vkitti-2/)
- **[bg]** BEHAVE and RICH use static (multi-view) cameras, so they do not test a moving SLAM camera; ADVIO (iPhone, crowded public spaces) gives camera GT from an inertial-plus-fixed-point method but no person annotations; CoDraw is a drawing-dialogue dataset unrelated to SLAM.

### Inferences
- For the user's indoor people-tracking-in-SLAM study, the realistic combination is: TUM walking_* / Bonn (crowd, person_tracking) / OpenLORIS for camera metrics, plus self-made MOT-format person box/mask annotations on a subset of these sequences for HOTA/IDF1. Bonn `person_tracking` (camera follows a person) and `crowd` are the most identity-relevant sequences.
- For metric (world-frame) person-position accuracy with a moving camera, 3DPW and EMDB are the only real-data options found; both are outdoor/in-the-wild human-pose datasets and require mapping person position to SMPL root/pelvis. Their camera trajectories make them usable for monocular SLAM ATE, but image content (close-up single subjects) differs from SLAM scenes.
- KITTI tracking/KITTI-MOTS remain the only standard real benchmark with pedestrian IDs + camera GT; results there are directly comparable with VDO-SLAM/DynoSAM camera numbers.

### Gaps
- Wild-SLAM (WildGS-SLAM, CVPR 2025) dataset annotation contents, ETH3D dynamic content, and TartanAir v2 human annotations were not checked this session.
- EMDB counts come from a secondary citing paper; EgoBody camera-pose provenance (HoloLens tracking) not verified.
- Whether any 2025–2026 dataset provides indoor mocap of both camera and people with tracking IDs was not found; this is a notable gap in the field (or in this search).

## 6. Runtime reporting conventions

### Takeaway
Dynamic SLAM papers usually report per-module mean latency on stated hardware, and often exclude pre-computed segmentation/optical flow from timings; real-time claims must therefore be read as "back-end real-time given perception inputs" unless the paper says otherwise.

### Cited Findings
- DynoSAM timings: feature tracking < 50 ms; camera + all object motion estimates ≈ 100 ms per frame; object motion refinement ≈ 250 ms per object; full-batch back-end 80–700 s; sliding window (size 20) ≈ 16 s average. Inputs are YOLOv8 masks and RAFT optical flow; the excerpt does not state hardware or whether perception time is included — [DynoSAM](https://arxiv.org/html/2501.11893v3)
- AB3DMOT reports 207.4 FPS on KITTI (tracking only; detections are inputs), hardware not stated on the abstract page — [AB3DMOT](https://arxiv.org/abs/2008.08063)

### Inferences
- A defensible runtime report for the user's system: per-frame mean and 95th-percentile latency for (a) segmentation, (b) tracking thread, (c) object association/optimisation, separately and end-to-end; whether segmentation runs on a separate thread/GPU; image resolution and network input size; CPU/GPU model; whether GUI/viewer was on (the user's own notes record that a GL window under WSLg adds ~5–8 ms). "Real-time" should mean throughput ≥ sensor frame rate (30 Hz TUM, 30 Hz OpenLORIS D435i) without dropping frames, or explicitly state the frame-skipping policy.
- When comparing with DynaSLAM-style systems, note whether their reported FPS uses offline masks.

### Gaps
- Runtime figures for VDO-SLAM, DynaSLAM II and ClusterVO were not verified this session.
