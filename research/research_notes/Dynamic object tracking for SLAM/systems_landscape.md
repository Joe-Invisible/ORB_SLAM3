# Landscape of class-agnostic, non-rigid and real-time dynamic SLAM / object tracking systems (2021–2026)

Conventions used in these notes:
- **[P]** = stated by the paper or project page, verified this session from the linked primary source (or a search snippet quoting it).
- **[M]** = from the researcher's prior knowledge of the paper; the link is the paper, but the specific detail was *not* re-checked this session. Treat as likely but unverified.
- **[I]** = the researcher's inference.
- Search budget was limited (~17 tool calls), so the per-system runtime numbers below are only those that could be confirmed; blanks are listed in Gaps.

## Q1. Which systems detect dynamic content without a fixed class list, and how do they compare?

### Takeaway
Since 2024 the field has moved from "YOLO/Mask R-CNN class list + geometric check" to class-agnostic cues: learned per-pixel uncertainty from foundation-model features (WildGS-SLAM, DROID-W), learned motion-probability maps inside a DROID-SLAM-style dense BA (MegaSaM, DynaMoN), and 3D point trackers that separate camera-induced from object-induced motion (LEAP-VO, BA-Track). These are the accuracy leaders on Bonn/TUM/DyCheck/Sintel, but nearly all are dense learned pipelines running at 0.2–15 FPS on a desktop GPU; almost none track objects as identified entities — they *down-weight or remove* dynamic pixels.

### System comparison table

Legend — Detect: SEM = closed semantic class list; MOT = geometric/flow motion segmentation; UNC = learned uncertainty; LMM = learned motion mask; PT = point-tracker based; OV = open-vocabulary / SAM; FF = feed-forward 3D foundation model. Entities: "remove" = dynamic content only rejected; "ID" = objects tracked with identities; "deform" = dynamic geometry reconstructed.

| System | Year / venue | Sensor | Detect | Entities | Rigid / non-rigid | Reported runtime + HW | Code | Headline result | Tag |
|---|---|---|---|---|---|---|---|---|---|
| WildGS-SLAM | 2025 CVPR | Mono RGB (+Metric3D depth prior) | UNC (DINOv2 → shallow MLP, trained online) | remove (+3DGS static map) | agnostic (any distractor) | 0.49–0.50 FPS full, ~2 FPS "fast" variant (GPU not stated in excerpt); 0.22–0.32 FPS measured by DROID-W on RTX 3090 | yes (GradientSpaces/WildGS-SLAM) | ATE 2.31 cm Bonn avg, 1.63 cm TUM subset, 1.51 cm full TUM dyn set | [P] |
| DROID-W (DROID-SLAM in the Wild) | 2026 CVPR | Mono RGB (+Metric3D) | UNC (multi-view DINOv2/FiT3D feature inconsistency) | remove | agnostic | 10.57 FPS Bonn, 14.92 TUM, 11.06 DyCheck on RTX 3090 + 16-core CPU | yes (MoyangLi00/DROID-W) | ATE 2.30 cm Bonn, 1.36 cm TUM, vs DROID-SLAM 4.91 / 1.62 | [P] |
| MegaSaM | 2025 CVPR | Mono video (casual, uncalibrated OK) | LMM (motion-probability net on DROID-SLAM BA) + DepthAnything/UniDepth priors | remove; outputs video depth | agnostic | ~0.7–1.0 s/frame; global BA → offline | yes (per [M]) | Sintel ATE 0.018 (calib), DyCheck 0.020 | [P] |
| BA-Track ("Back on Track") | 2025 (arXiv 2504.14516; Oxford VGG) | Mono video | PT (3D point tracker predicts tracks, visibility, dynamic label; decouples static motion) | dynamic points kept as tracks (dense dynamic recon) | agnostic | not found | project page exists | not retrieved | [P] method; numbers gap |
| LEAP-VO | 2024 CVPR | Mono | PT (long-term any-point tracking with dynamic-track estimation) | remove | agnostic | 1.3 s/frame as reported in MegaSaM's table | yes [M] | Sintel ATE 0.041 (MegaSaM table) | [P]/[M] |
| ParticleSfM | 2022 ECCV | Mono video | PT + trajectory motion segmentation net | remove | agnostic | 21 s/frame (MegaSaM table) — offline | yes [M] | Sintel ATE 0.062 / 0.057 | [P]/[M] |
| CasualSAM | 2022 ECCV [M] | Mono video | joint depth/pose optimisation with uncertainty | remove | agnostic | 1.6 min/frame (MegaSaM table) | yes [M] | Sintel ATE 0.036 | [P] |
| MonST3R | 2025 ICLR | Mono video | FF (DUSt3R fine-tuned on dynamic data; per-timestep pointmaps) + sliding-window global alignment | geometry of everything per frame | agnostic | 1.0 s/frame (MegaSaM table) | yes [M] | Bonn ATE 7.85 cm, TUM 19.45 cm (DROID-W table) — much worse than optimisation SLAM | [P] |
| CUT3R / TTT3R | 2025 CVPR / 2025 [M] | Mono stream | FF recurrent state (streaming) | geometry per frame | agnostic | not found | yes [M] | TTT3R: Bonn 22.55 cm, TUM 24.33 cm (DROID-W table) | [P] |
| Human3R | 2026 ICLR | Mono stream | FF (CUT3R + human prior) | multi-person SMPL-X meshes, all at once | non-rigid humans | 13.6–15.9 FPS (ViT-S/672) on RTX 4090; >5 FPS ViT-L/896 | yes [M] | — | [P] |
| DG-SLAM | 2024 NeurIPS | RGB-D | MOT + semantic (hybrid masks) [M] | remove (+3DGS) | agnostic-ish | ~2 FPS on RTX 3090 Ti, ~9 GB | not open source (per WildGS table) | TUM f3/ws 0.6, f3/wx 1.6, f3/wr 4.3 cm | [P] |
| RoDyn-SLAM | 2024 RA-L | RGB-D | flow-based motion mask + semantic prior [M] | remove (NeRF) | agnostic-ish | not found | not open source (per WildGS table) | TUM f3/ws 1.7, f3/wx 8.3, f3/whs 5.6 cm | [P] |
| DDN-SLAM | 2024 [M] | RGB-D | semantic + depth-guided [M] | remove (neural) | class list | not found | not open source (per WildGS table) | Bonn avg 2.91, TUM subset 2.15 cm | [P] |
| DynaSLAM (N+G) | 2018 RA-L (baseline) | RGB-D / mono / stereo | SEM (Mask R-CNN) + multi-view geometry | remove | class list | not real-time | yes | Bonn 6.45, TUM 2.03 cm (WildGS table) | [P] |
| Splat-SLAM / MonoGS (static baselines) | 2024 | Mono | none | — | — | — | yes | MonoGS: Bonn 22.80 cm; Splat-SLAM fails on Crowd | [P] |
| NGD-SLAM | 2025 IROS (arXiv 2405.07392) | RGB-D / mono (ORB-SLAM3-based) | SEM (YOLO in separate thread) + mask propagation + flow | remove | class list (YOLO classes) | 56 FPS (v1/v2) / 60 FPS (v3) tracking on laptop **CPU, no GPU** | yes (yuhaozhang7/NGD-SLAM) | TUM/Bonn (numbers not retrieved) | [P] |
| DynoSAM | 2025 T-RO | Stereo / RGB-D (+ instance masks, flow) | instance seg / flow front-end [M] | **ID** — object poses/motions + structure in factor graph (GTSAM) | rigid | not found (RA-L 2026 follow-up "Online Dynamic SLAM with ISAM" listed as real-time) | yes (ACFR-RPG/DynOSAM, C++/ROS 2) | "state-of-the-art motion estimation" indoor/outdoor (author claim) | [P] |
| 4DTAM | 2025 CVPR | RGB-D | none needed: whole scene non-rigid | deform (dynamic surface Gaussians) | non-rigid | ~1.5 FPS | yes (muskie82/4dtam) | — | [P] |
| PG-SLAM | 2025 T-RO (arXiv 2411.15800) | RGB-D | detection of humans/animals + flow for rigid items | **deform + entity**: SMPL-attached Gaussians deformed by MLP; flow-tracked rigid items | both (humans/quadrupeds non-rigid, items rigid) | not found | not listed | Bonn, NeuMan + new dataset | [P] |
| Flow4DGS-SLAM | 2026 CVPR (Highlight) | — | flow-based, class-agnostic | deform (4DGS) | non-rigid | not found | yes | — | listed in awesome list only |
| Pi3MOS-SLAM ("Dynamic Visual SLAM using a General 3D Prior") | 2026 CVPR | Mono | FF 3D prior for moving-object segmentation | remove | agnostic | not found | yes (PRBonn) | — | listed only |
| DynaGSLAM | 2026 WACV | RGB-D [M] | — | **ID** + motion prediction of Gaussians, real-time claim | — | not found | yes | — | listed only |

Additional 2025–2026 class-agnostic systems that appeared in the curated list but were not examined: RU4D-SLAM (CVPR Findings 2026), QUORUM and RADIO-ViPE (open-vocabulary, 2026), SInDSLAM (TCSVT 2025, geometry + optical flow), SLAM-X (ACM MM 2025, zero-shot segmentation + flow), Dy3DGS-SLAM (ICRA 2025, mono flow + depth), Gassidy (ICRA 2025), UP-SLAM (2025, training-free uncertainty), CAD-SLAM (2025), GGD-SLAM (ICRA 2026), WildFlow (arXiv 2612.03881, online flow-residual learning), FLoTS-SLAM (arXiv 2610.23496, flow-derived uncertainty), All-St3R SLAM (arXiv 2610.16143, "real-time RGB dynamic SLAM with pixel-wise motion masking"), SCOUT-SLAM (arXiv 2609.14634). — [awesome_dynamic_slam](https://github.com/zhuhu00/awesome_dynamic_slam); [DROID-W search results](https://arxiv.org/html/2603.19076v1)

### Cited Findings
- WildGS-SLAM is monocular-RGB only, predicts a per-pixel uncertainty map with a shallow MLP on DINOv2 features, trains that MLP online, and uses the uncertainty to weight DROID-SLAM-style dense BA and the 3DGS mapping loss — [WildGS-SLAM arXiv](https://arxiv.org/html/2504.03886)
- WildGS-SLAM runtime: full 0.49 FPS (Wild-SLAM data) / 0.50 FPS (Bonn); "fast" variant 1.96 / 2.13 FPS with small ATE cost (0.46→0.48 cm, 2.31→2.47 cm) — [WildGS-SLAM arXiv, Table 9](https://arxiv.org/html/2504.03886)
- WildGS-SLAM ATE RMSE: Bonn avg 2.31 cm vs MegaSaM 3.51, DDN-SLAM 2.91, DynaSLAM (N+G) 6.45, MonST3R-SW 7.3, MonoGS 22.80; TUM subset 1.63 (tied with MegaSaM), DynaSLAM 2.03, DDN-SLAM 2.15 — [WildGS-SLAM arXiv](https://arxiv.org/html/2504.03886)
- WildGS-SLAM marks DG-SLAM, RoDyn-SLAM and DDN-SLAM as not open source; stated limitations: uncertainty predictor struggles when few views see a region; uncertainty maps blurry because DINOv2 outputs at 1/14 resolution — [WildGS-SLAM arXiv](https://arxiv.org/html/2504.03886)
- DROID-W (CVPR 2026) derives dynamic uncertainty from multi-view DINOv2 (FiT3D-refined) feature inconsistency inside uncertainty-aware DBA, with Metric3D depth regularisation; runs 10.57 / 14.92 / 11.06 FPS on Bonn / TUM / DyCheck on an RTX 3090 (DROID-SLAM 19.89 / 26.97 / 17.50; WildGS-SLAM 0.22 / 0.32 / 0.18) — [DROID-W arXiv](https://arxiv.org/html/2603.19076v1), [CVPR 2026 paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_DROID-SLAM_in_the_Wild_CVPR_2026_paper.pdf)
- DROID-W ATE: Bonn 2.30 cm, TUM 1.36 cm, DyCheck 0.034 m; MonST3R 7.85 / 19.45 cm; TTT3R 22.55 / 24.33 cm. Authors' limitations: uncertainty unreliable during initialisation; suppressing a large moving object can starve tracking of background features — [DROID-W arXiv](https://arxiv.org/html/2603.19076v1)
- A later paper (WildFlow) reports DROID-W 0.230 m vs WildFlow 0.217 m average ATE on the DROID-W outdoor sequences — [WildFlow arXiv (search snippet)](https://arxiv.org/pdf/2612.03881)
- MegaSaM predicts per-frame object-movement maps that multiply flow confidence in DROID-SLAM-derived BA, initialises disparity from Depth Anything aligned with UniDepth, and only adds mono-depth regularisation when parallax is insufficient (Hessian check). Training ~4 days on 8×A100 — [MegaSaM arXiv](https://arxiv.org/html/2412.04463v1)
- MegaSaM time per frame 1.0 s (Sintel), 0.8 s (DyCheck); Sintel ATE 0.018 calibrated vs CasualSAM 0.036, LEAP-VO 0.041, ParticleSfM 0.062; reported times CasualSAM 1.6 min, ParticleSfM 21 s, LEAP-VO 1.3 s, MonST3R 1.0 s. Limitations: fails when moving objects dominate the image, or when object and camera motion are collinear — [MegaSaM arXiv](https://arxiv.org/html/2412.04463v1), [CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Li_MegaSaM_Accurate_Fast_and_Robust_Structure_and_Motion_from_Casual_CVPR_2025_paper.pdf)
- BA-Track uses a 3D point tracker that outputs local 3D tracks, visibility and dynamic labels, and decouples the camera-induced (static) component of each query point's motion so BA can use all points — [BA-Track project page](https://wrchen530.github.io/projects/batrack/), [paper PDF](https://www.robots.ox.ac.uk/~vedaldi/assets/pubs/chen25back.pdf)
- MonST3R estimates a pointmap per timestep and needs sliding-window per-video global alignment as post-processing; CUT3R is the streaming alternative with a continuous state; follow-up MUT3R reports that dynamic content still corrupts CUT3R's memory — [MonST3R arXiv](https://arxiv.org/abs/2410.03825), [MUT3R arXiv](https://arxiv.org/html/2512.03939v1)
- DG-SLAM runs at ~2 FPS on Bonn on an RTX 3090 Ti using ~9 GB; the "300 FPS" in its abstract refers to Gaussian rasterisation, not the SLAM pipeline — [DG-SLAM arXiv](https://arxiv.org/pdf/2411.08373)
- NGD-SLAM (ORB-SLAM3-based) propagates YOLO masks from a separate semantic thread so tracking is decoupled from the network, uses hybrid optical-flow + ORB tracking, and reports 56 FPS (v1/v2) / 60 FPS (v3) tracking on a laptop CPU without GPU; it treats >30 FPS (TUM/Bonn sensor rate) as real-time; code released — [NGD-SLAM arXiv v3](https://arxiv.org/html/2405.07392v3), [GitHub via awesome list](https://github.com/zhuhu00/awesome_dynamic_slam)
- DynoSAM (T-RO 2025): open-source C++/ROS 2, GTSAM factor-graph framework that jointly estimates camera poses, static map, object motions/poses and object structure, intended to compare dynamic-SLAM formulations — [DynoSAM arXiv](https://arxiv.org/abs/2501.11893), [project page](https://acfr-rpg.github.io/DynOSAM/)
- [M] DytanVO (ICRA 2023) is a learning-based monocular VO that iteratively refines camera motion and a motion-segmentation mask (class-agnostic); described as the first supervised learning VO for dynamic environments — [DytanVO arXiv](https://arxiv.org/html/2209.08430.pdf)
- [M] DynaMoN (2023/2024) adds motion and semantic segmentation to DROID-SLAM's dense BA — [DynaMoN arXiv](https://arxiv.org/abs/2309.08927) (detail not re-verified this session)
- [M] Older class-agnostic geometric systems used as reference points: FlowFusion (ICRA 2020, optical-flow residual segmentation, RGB-D); ClusterVO (CVPR 2020, stereo, clusters landmarks into rigid bodies, tracked with identity); RigidMask (CVPR 2021, rigid-body segmentation from flow + depth); DeFlowSLAM (2022, "dual-flow" static/dynamic decomposition on DROID-SLAM). None were re-verified this session.

### Inferences
- [I] Accuracy on TUM/Bonn has nearly saturated among the best methods (1.4–2.3 cm ATE); the differentiators now are runtime, monocular-only operation, and robustness when a moving object fills the view — the same failure mode both MegaSaM and DROID-W report, and the one most relevant to a person walking close to a handheld camera.
- [I] "Uncertainty" methods (WildGS, DROID-W) are fully class-agnostic but produce *no object entities*: they tell you which pixels to ignore, not "person #3 is here". For a project whose goal is tracking people with identities, they are relevant as a front-end idea (a learned outlier weight), not as an object tracker.
- [I] Feed-forward 3D foundation models (MonST3R, CUT3R, TTT3R) are an order of magnitude worse in ATE than optimisation-based SLAM on TUM/Bonn per DROID-W's table, so they are not a drop-in replacement for ORB-SLAM3 tracking.

### Gaps
- Runtime/hardware for BA-Track, LEAP-VO (beyond MegaSaM's 1.3 s/frame), DytanVO, DynaMoN, RoDyn-SLAM, CUT3R, DDN-SLAM, Gassidy, NID-SLAM could not be retrieved within the budget (BA-Track PDF exceeded fetch size).
- MegaSaM's own inference GPU is not stated in the extracted text (baselines were run on A100).
- The 2026 systems (Pi3MOS-SLAM, Flow4DGS-SLAM, RU4D-SLAM, All-St3R SLAM, DynaGSLAM, QUORUM, RADIO-ViPE) were identified only via a curated list/search snippets; their method details, runtimes and results are unverified.
- No SAM-/open-vocabulary-based dynamic SLAM was examined in depth; QUORUM, RADIO-ViPE and SLAM-X are the leads.

## Q2. Which systems explicitly track non-rigid objects such as humans, and how?

### Takeaway
Three families exist: (a) human-mesh methods that jointly estimate camera and SMPL bodies (SLAHMR, WHAM, TRAM, Human3R), which give identities and articulated state but only for humans; (b) Gaussian/4D SLAM systems that attach deformable splats to body models (PG-SLAM) or deform the whole surface (4DTAM, 4DGS-SLAM, D4DGS-SLAM, Flow4DGS-SLAM); and (c) object-level factor-graph SLAM (DynoSAM, VDO-SLAM, DynaSLAM II, ClusterVO) that tracks identities but assumes rigidity. Only Human3R (~15 FPS, RTX 4090) reports near-real-time operation among the non-rigid ones found.

### Cited Findings
- Human3R (ICLR 2026) reconstructs multiple humans (SMPL-X), scene and camera in one feed-forward streaming pass built on CUT3R; ViT-S/672 variant runs 13.59–15.87 FPS on an RTX 4090; ViT-L/896 stays >5 FPS — [Human3R arXiv](https://arxiv.org/html/2510.06219), [PDF](https://arxiv.org/pdf/2510.06219)
- Human3R's paper states TRAM supports multi-person reconstruction but is offline at 0.86 FPS — [Human3R arXiv](https://arxiv.org/pdf/2510.06219)
- WHAM (CVPR 2024) reports its core network runs at 200 FPS but depends on several upstream modules (detection/2D pose/SLAM); WHAM reports SLAHMR at 260 min per 1000 frames (<0.1 FPS); another paper puts the full WHAM pipeline at ~4.6 FPS — [WHAM arXiv](https://arxiv.org/pdf/2312.07531); full-pipeline figure from [search summary of a comparison paper](https://arxiv.org/pdf/2510.06219) (exact source paper uncertain)
- "Humans as Checkerboards" uses human body size to calibrate monocular camera-motion scale for world-coordinate human mesh recovery — [arXiv 2407.00574](https://arxiv.org/pdf/2407.00574)
- PG-SLAM (T-RO, arXiv Nov 2024) represents humans/quadrupeds with Gaussians attached to SMPL and deformed over time by an MLP, tracks rigid items with optical flow, and reconstructs the static background in local maps; evaluated on Bonn, NeuMan and a new highly-dynamic dataset — [PG-SLAM arXiv](https://arxiv.org/pdf/2411.15800)
- 4DTAM (CVPR 2025) performs non-rigid tracking and mapping with dynamic surface Gaussians and runs at ~1.5 FPS — [4DTAM arXiv](https://arxiv.org/pdf/2505.22859) (FPS via search snippet)
- Other 2025 non-rigid Gaussian SLAM listed: 4D Gaussian Splatting SLAM (ICCV 2025), Dynamics-Aware 4DGS SLAM (IROS 2025), D²GSLAM (arXiv 2512.09411); DynoSLAM (arXiv 2026) uses social/human motion priors — [awesome_dynamic_slam](https://github.com/zhuhu00/awesome_dynamic_slam), [Dynamics-aware 4DGS SLAM](https://arxiv.org/pdf/2504.04844), [D²GSLAM](https://arxiv.org/pdf/2512.09411)
- DynoSAM jointly estimates object motion/pose and structure in a factor graph; its authors note there is no consensus on object reference-frame definitions or how to estimate object motion in SLAM — [DynoSAM arXiv](https://arxiv.org/pdf/2501.11893)
- [M] SLAHMR (CVPR 2023) optimises camera (DROID-SLAM init), multiple SMPL humans and a motion prior jointly, offline; TRAM (ECCV 2024) uses masked DROID-SLAM for camera + metric scale from scene depth, then a video transformer for human motion; GVHMR (SIGGRAPH Asia 2024) estimates gravity-view coordinates — [SLAHMR](https://arxiv.org/abs/2302.12827), [TRAM](https://arxiv.org/abs/2403.17346) (details not re-verified this session)
- [M] AirDOS (2021) models articulated objects (humans) with rigidity/motion constraints in a SLAM factor graph — listed as ID+NR in [awesome_dynamic_slam](https://github.com/zhuhu00/awesome_dynamic_slam)

### Inferences
- [I] For tracking people as non-rigid entities in a feature-based SLAM, the lightweight design point is: rigid-free entity state (centroid/bounding volume + velocity, or a coarse body model) with identity, rather than deformable splats. Dense non-rigid reconstruction (4DTAM, PG-SLAM, 4DGS) is 1–2 FPS-class and RGB-D-heavy.
- [I] TRAM's recipe (mask humans out of the SLAM front-end, estimate scale from the static scene, then estimate human motion separately) maps well onto ORB-SLAM3 + YOLO masks + a per-person state, and is the closest "offline reference" for a student system.
- [I] Human-centric methods give a body-size scale cue; this is relevant to monocular person range estimation (the "humans as checkerboards" idea parallels the size prior already explored in this project).

### Gaps
- No real-time (≥15 FPS) system was found that combines SLAM with *class-agnostic* non-rigid object tracking with identities; Human3R is real-time-ish but human-only and needs an RTX 4090.
- Runtime of PG-SLAM, 4DGS-SLAM (ICCV 2025), D4DGS-SLAM, Flow4DGS-SLAM not retrieved.
- PG-SLAM's journal year is cited as T-RO by others; the exact year was not confirmed from the publisher page.

## Q3. Which report real-time operation, and which are offline?

### Takeaway
Real-time (≥ camera rate) is reported almost only by feature-based systems built on ORB-SLAM3 with asynchronous segmentation (NGD-SLAM 56–60 FPS on CPU) and by classical object-SLAM; learned dense dynamic SLAM tops out around 10–15 FPS on an RTX 3090 (DROID-W) and Gaussian/neural dynamic SLAM is 0.2–2 FPS. 4D/structure-from-motion methods (MegaSaM, ParticleSfM, CasualSAM, SLAHMR, TRAM) are offline.

### Cited Findings
- Real-time / near real-time:
  - NGD-SLAM: 56 FPS (v1/v2), 60 FPS (v3) tracking on a laptop CPU, no GPU — [arXiv 2405.07392v3](https://arxiv.org/html/2405.07392v3)
  - DROID-W: 10.57–14.92 FPS, RTX 3090 — [DROID-W](https://arxiv.org/html/2603.19076v1)
  - Human3R: 13.6–15.9 FPS (small model), RTX 4090 — [Human3R](https://arxiv.org/html/2510.06219)
  - DROID-SLAM (non-dynamic reference): 17.5–27 FPS on RTX 3090 — [DROID-W Table 5](https://arxiv.org/html/2603.19076v1)
  - Listed as real-time without verified numbers: DynaGSLAM (WACV 2026), DQO-MAP (RA-L 2025), "Online Dynamic SLAM with Incremental Smoothing and Mapping" (RA-L 2026, in DynoSAM), All-St3R SLAM (2026) — [awesome_dynamic_slam](https://github.com/zhuhu00/awesome_dynamic_slam), [All-St3R SLAM](https://arxiv.org/pdf/2610.16143)
- Slow / offline:
  - WildGS-SLAM: 0.49–0.50 FPS (fast variant ~2 FPS); 0.18–0.32 FPS measured by DROID-W; a later survey quotes 1525.64 ms/frame on a long Crowd sequence — [WildGS-SLAM](https://arxiv.org/html/2504.03886), [DROID-W](https://arxiv.org/html/2603.19076v1), [survey 2610.17513 (snippet)](https://arxiv.org/pdf/2610.17513)
  - DG-SLAM: ~2 FPS, RTX 3090 Ti — [DG-SLAM](https://arxiv.org/pdf/2411.08373)
  - 4DTAM: ~1.5 FPS — [4DTAM](https://arxiv.org/pdf/2505.22859)
  - MegaSaM 0.7–1.0 s/frame; LEAP-VO 1.3 s; MonST3R 1.0 s; ParticleSfM 21 s; CasualSAM 1.6 min (per frame, MegaSaM table) — [MegaSaM](https://arxiv.org/html/2412.04463v1)
  - TRAM 0.86 FPS; SLAHMR <0.1 FPS (260 min / 1000 frames) — [Human3R](https://arxiv.org/pdf/2510.06219), [WHAM](https://arxiv.org/pdf/2312.07531)

### Inferences
- [I] Numbers are not comparable across papers: hardware ranges from laptop CPU to RTX 4090/A100, and "per frame" figures for MegaSaM-style offline methods amortise a global optimisation.
- [I] On a single consumer laptop GPU under WSL, only the ORB-SLAM3-family (NGD-SLAM-like asynchronous masking) is realistically ≥ camera rate; DROID-W would likely drop below 10 FPS on a laptop GPU (inference from its 3090 numbers and DINOv2 + Metric3D cost).

### Gaps
- Several "real-time" claims in the curated list are from titles/descriptions only.
- No paper found reports runtime on a laptop-class GPU for the learned dynamic SLAM systems.

## Q4. Which are practical to combine with a feature-based SLAM like ORB-SLAM3?

### Takeaway
Directly reusable with ORB-SLAM3: asynchronous instance-segmentation + mask propagation (NGD-SLAM pattern), factor-graph object state with identities (DynoSAM formulation, VDO-SLAM/DynaSLAM II style), and human-body priors for scale/state. Ideas portable as add-on modules: a learned per-pixel/per-feature uncertainty (DROID-W style, but needs DINOv2), and point-tracker-based dynamic labelling (LEAP-VO/BA-Track, but heavy). Dense DROID-SLAM/3DGS/4D pipelines (WildGS, MegaSaM, MonST3R, 4DTAM, PG-SLAM) require replacing the SLAM back-end.

### Cited Findings
- NGD-SLAM is built on ORB-SLAM3 and decouples YOLO masking from tracking via mask propagation, reaching ~60 FPS on CPU; open source — [NGD-SLAM](https://arxiv.org/html/2405.07392v3)
- DynoSAM is an open-source C++ GTSAM/ROS 2 framework designed to plug in and compare dynamic-SLAM formulations (camera, static map, object motion, object structure) — [DynoSAM](https://arxiv.org/abs/2501.11893), [code](https://github.com/ACFR-RPG/DynOSAM)
- WildGS-SLAM, DROID-W and MegaSaM are all built on DROID-SLAM-style dense differentiable BA rather than sparse features — [WildGS](https://arxiv.org/html/2504.03886), [DROID-W](https://arxiv.org/html/2603.19076v1), [MegaSaM](https://arxiv.org/html/2412.04463v1)
- DROID-W's uncertainty is a small learned affine mapping + Softplus on feature inconsistency optimised by gradient descent — i.e. the uncertainty head itself is light; the cost is in DINOv2 and Metric3D — [DROID-W](https://arxiv.org/html/2603.19076v1)
- [M] Feature-based class-list systems that sit directly on ORB-SLAM2/3 include DynaSLAM, DS-SLAM, Detect-SLAM, Crowd-SLAM (JIRS 2021, human-heavy scenes, code available), and DynaSLAM II (object tracking with rigid BA) — [Crowd-SLAM code](https://github.com/virgolinosoares/Crowd-SLAM)
- Visual-inertial dynamic variants exist that suit a mono-inertial ORB-SLAM3 setting: DynaVINS (RA-L 2022) and Dynamic-VINS (IROS 2022), both with code — [awesome_dynamic_slam](https://github.com/zhuhu00/awesome_dynamic_slam)

### Inferences
- [I] For the user's setting (ORB-SLAM3 mono / mono-inertial / RGB-D, YOLO-seg 320×320 off the tracking thread, people as main targets), the highest-value, realistic borrowings are: (1) NGD-SLAM's mask propagation to bridge segmentation latency; (2) a DynoSAM/VDO-SLAM-style per-object factor (centroid or SE(3)+velocity with a constant-velocity prior) with identity, relaxed for non-rigid people (centroid/ground-contact rather than full SE(3)); (3) a cheap class-agnostic geometric residual check (epipolar / flow residual, as in FlowFusion/DytanVO lineage) to catch moving things YOLO does not label; (4) IMU-aided rejection (DynaVINS idea) for the mono-inertial mode.
- [I] Point trackers (CoTracker-family, as used by LEAP-VO/BA-Track) are attractive for identity persistence through occlusion but, at reported 1+ s/frame for LEAP-VO, are not camera-rate on a laptop; a windowed/sparse use (only on person masks, every N frames) might be feasible but is untested.
- [I] Human3R or TRAM could serve as offline "reference trajectories" for people in recorded datasets, to evaluate a lightweight online tracker.

### Gaps
- No found paper quantifies running CoTracker/LEAP-style trackers sparsely inside ORB-SLAM3.
- Compatibility of DynoSAM's front-end with monocular (no depth) input was not checked.

## Q5. What gaps / open problems do recent surveys identify?

### Takeaway
Recurrent open problems: closed-set detectors miss unknown movers; joint camera + object motion estimation lacks a standard formulation and benchmarks; real-time on edge hardware; robustness when dynamic objects dominate the view or move collinearly with the camera; and few open-source dynamic-object SLAM libraries / datasets.

### Cited Findings
- CAD-SLAM argues pre-trained-detector methods only handle a closed set of dynamic categories and that jointly estimating camera and object motion remains difficult — [CAD-SLAM arXiv](https://arxiv.org/html/2505.19420)
- DynoSAM reports a lack of open-source dynamic SLAM libraries and datasets, and inconsistent object reference-frame definitions that hamper comparison — [DynoSAM](https://arxiv.org/pdf/2501.11893)
- A 2025 visual SLAM survey lists dynamic object handling, long-term consistency and real-time performance on edge devices as bottlenecks and calls for predicting object trajectories and interactions — [THESAI 2025 survey](https://thesai.org/Downloads/Volume16No10/Paper_40-A_Comprehensive_Survey_of_Visual_SLAM_Technology.pdf) (lower-tier venue)
- Classic framing (Saputra et al., ACM CSUR 2018): robust reconstruction, segmentation & tracking of dynamic objects, and joint motion segmentation + reconstruction — [ACM CSUR](https://dl.acm.org/doi/abs/10.1145/3177853)
- Method papers' own limitations: dominance of moving objects and collinear motion (MegaSaM), unreliable uncertainty at initialisation and loss of background features (DROID-W), few-view distractors and low-resolution uncertainty (WildGS-SLAM), dynamic content corrupting streaming memory (MUT3R on CUT3R) — [MegaSaM](https://arxiv.org/html/2412.04463v1), [DROID-W](https://arxiv.org/html/2603.19076v1), [WildGS](https://arxiv.org/html/2504.03886), [MUT3R](https://arxiv.org/html/2512.03939v1)
- Other surveys located but not read: "Semantic Visual SLAM: A Survey on State of the Art, Challenges, and Future Directions" (arXiv 2510.00783); "A Survey of Visual SLAM in Dynamic Environment: The Evolution From Geometric to Semantic Approaches"; "Gaussian Splatting for Real-Time Scene Reconstruction: Methods, Systems, and Trade-offs" (arXiv 2610.17513); a review of robotic world models for dynamic environments based on factor and scene graphs — [2510.00783](https://arxiv.org/pdf/2510.00783), [Semantic Scholar](https://www.semanticscholar.org/paper/A-Survey-of-Visual-SLAM-in-Dynamic-Environment:-The-Wang-Tian/0f8244af4f573b27fcde5d4ef2f3160f1dbeb664), [2610.17513](https://arxiv.org/pdf/2610.17513), [ResearchGate](https://www.researchgate.net/publication/415374454_A_Review_Of_Robotic_World_Models_For_Dynamic_Environments_Based_On_Factor_And_Scene_Graphs)

### Inferences
- [I] The gap most relevant to this project: there is no established real-time, class-agnostic method that both rejects movers from SLAM *and* maintains identities for non-rigid objects; most class-agnostic work removes, and most identity-tracking work is rigid and class-specific.
- [I] Benchmarks are camera-centric (ATE/RPE on TUM walking, Bonn, Sintel, DyCheck); object-level tracking metrics (identity switches, MOTA/HOTA, object pose error) are rarely reported by the class-agnostic SLAM papers above.

### Gaps
- The 2025–2026 surveys listed above were not read in full; their specific open-problem lists are not captured here.
- No survey dedicated to non-rigid / human tracking within SLAM was found.
