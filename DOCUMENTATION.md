# SMPL-X fitting stage — technical description

This document describes the fitting method of this repository, with its rationale and equations, at the level of detail of a technical report. [`README.md`](README.md) covers installation, data layout, usage, configuration keys, output files and the log; this document does not repeat them. Code is referenced as `file.py:function`. Every statement was checked against the code on 2026-11-04. The numbers are the defaults of the code and of `cfg_files/fit_smplx_final.yaml`; README §3.3 and §4 give the configuration key of each one.

## Contents

1. [Overview](#1-overview)
2. [Code map](#2-code-map)
3. [Data representation](#3-data-representation)
4. [Body model](#4-body-model)
5. [Fitting method](#5-fitting-method)
   - [5.1 Stage 0 — shape from bone lengths](#51-stage-0--shape-from-bone-lengths)
   - [5.2 Static root solve](#52-static-root-solve)
   - [5.3 Static legs](#53-static-legs)
   - [5.4 Stage A — windowed body fit](#54-stage-a--windowed-body-fit)
   - [5.5 Stage B — hands](#55-stage-b--hands)
   - [5.6 Stage B — head](#56-stage-b--head)
   - [5.7 Stage C — whole-sequence smoothing](#57-stage-c--whole-sequence-smoothing)
6. [Robustifier, priors and temporal terms](#6-robustifier-priors-and-temporal-terms)
7. [Optimization mechanics](#7-optimization-mechanics)
8. [Relation to SMPLify-X](#8-relation-to-smplify-x)
9. [Limitations and known issues](#9-limitations-and-known-issues)

---

## 1. Overview

The stage fits the [SMPL-X](https://smpl-x.is.tue.mpg.de/) body model to multi-view recordings of two people seated at a table, filmed by six calibrated cameras. For each session, activity and person it estimates, for every frame $i = 1, \dots, N$, a full SMPL-X parameter set: one shape $\beta$ shared by all frames, the body pose $\theta_i$, the root orientation $\varphi_i$ and translation $t_i$, the two hand poses, the jaw pose, the expression and the two eye poses.

**Inputs** (README §2.1): the 3D keypoints triangulated by the MKER stage (17 COCO body points, 2 × 21 hand points, 68 face landmarks, each with a confidence), the SMPLer-X estimate fused across views (initial $\beta$, $\theta_i$, $\varphi_i$, $t_i$), the WiLoR hand poses fused across views, the per-camera 2D RTMO body keypoints, and the per-camera SMPLer-X estimate of the back camera GB.

**Constraints of the setting.** The participants sit at a table for the whole session. Their knees and ankles are essentially never triangulated and their hips rarely, because the table hides them from all cameras but one. Their shoulders lean over the table, while their hips barely move when they are visible. Five decisions follow from this:

1. **Shape before pose.** Bone lengths do not depend on the pose, so $\beta$ is fitted once to the observed bone lengths (§5.1) instead of being left to the pose fit.
2. **One static root.** A per-frame root would be placed by the leaning shoulders, and root position and spine bend cannot be told apart frame by frame. One root is solved robustly for the whole sequence (§5.2); Stage A then lets each frame's root move only a few centimetres from it.
3. **Static legs.** The legs are held at the seated pose seen by GB, the only camera that sees them (§5.3).
4. **Windowed temporal fit.** Frames are optimized jointly in overlapping windows, coupled to their neighbours on both sides (§5.4), instead of one by one; the hands and the head are refined in the same windows (§5.5, §5.6).
5. **Global smoothing.** Every trajectory is finally smoothed over the whole sequence in closed form (§5.7).

**Order of the steps** (`main.py:main`): load the keypoints, gap-fill them and build the data weights (§3.2); load the GB leg pose (§5.3); Stage 0 (§5.1); hip seed and static root, with the leg re-alignment (§5.2); Stage A (§5.4); hands (§5.5); head (§5.6); Stage C (§5.7); write one JSON line per frame (README §5).

---

## 2. Code map

| Module | Content |
|---|---|
| `fitter_pipeline.py` | Finds every (session, activity, person), loads the calibration, and runs `main.main` for the two people in two spawned processes. |
| `main.py` | Fit of one sequence: input preparation, order of the stages, diagnostics, output writing. |
| `data_parser.py` | `CustomDataset`: reads the five input files, builds the 127-row keypoint array and the model-to-data joint map. |
| `cvars.py` | Keypoint pre-processing constants (`KP_CONF_POWER`, `KP_FILL_MAX_GAP`, `KP_FILL_CONF`) and the seated leg template (`SEATED_LEGS`). |
| `prior.py` | GMM body-pose prior (`MaxMixturePrior`), angle prior (`SMPLifyAnglePrior`), L2 prior. |
| `utils.py` | `JointMapper`, `aa_nearest` (axis-angle unwrapping), camera tensors and the differentiable OpenCV projection `_project_to_pixels`. |
| `temporal_window/_common.py` | Window geometry, boundary and cervical weights, loss cap, difference operators $D_1$, $D_2$, axis-angle unwrapping, 6D rotations. |
| `temporal_window/betas.py` | Stage 0 (`refine_betas_bone_lengths`). |
| `temporal_window/legs.py` | Static legs (`load_static_leg_pose`, `align_hips_to_root`). |
| `temporal_window/root.py` | Hip seed (`lift_hip_seed`), static root (`solve_static_root`), multi-view 2D inputs (`build_root_2d_inputs`). |
| `temporal_window/body.py` | Stage A (`run_windowed`, `refine_window_body`). |
| `temporal_window/hands.py` | Stage B, hands (`run_windowed_hands`, `refine_window_hands`). |
| `temporal_window/head.py` | Stage B, head (`run_windowed_head`, `refine_window_head`, `build_face_landmark_embedding`). |
| `temporal_window/smoothing.py` | Stage C (`smooth_all_outputs`, `smooth_sequence`). |

---

## 3. Data representation

### 3.1 Keypoints

`CustomDataset` stacks the four triangulation files into one array of 127 rows per frame, $[\hat x_{i,j}, c_{i,j}]$ with $\hat x_{i,j} \in \mathbb{R}^3$ (metres, world frame of the calibration) and confidence $c_{i,j} \in [0, 1]$:

| Rows | Content |
|---|---|
| 0–16 | body, COCO-17 order: nose, left/right eye, left/right ear, left/right shoulder, left/right elbow, left/right wrist, left/right hip, left/right knee, left/right ankle |
| 17–37 | left hand: wrist, then thumb, index, middle, ring and little finger, 4 points each from base to tip |
| 38–58 | right hand, same order |
| 59–75 | face contour (68-point indices 0–16), not fitted |
| 76–126 | brows, nose, eyes and mouth (68-point indices 17–67) |

A point with a NaN coordinate or a non-positive confidence is set to zero and counts as missing. The body wrists (rows 9, 10) are replaced by the hand-file wrists (rows 17, 38) wherever the latter are observed; otherwise the hand wrist is copied from the body (`CustomDataset.__init__`).

`JointMapper` selects, for rows 0–58, the SMPL-X joints that correspond to the data rows (SMPL-X joints 55, 57, 56, 59, 58, 16–21, 1, 2, 4, 5, 7, 8 for the body; the wrist, finger joints and fingertip vertices for the hands), so that model row $j$ and data row $j$ are the same point. The 51 inner face landmarks are compared with points on the mesh surface instead (§5.6). (The mapper's own face rows do not line up with the data rows; README §7.2.)

### 3.2 Gap-filling and data weights

**Gap-filling** (`main.py:_gap_fill_keypoints`). A keypoint counts as missing in a frame if $c_{i,j} \le 0.1$ (`joint_conf_threshold`). A run of at most 3 missing frames between two observed frames is filled by linear interpolation of the position, with confidence 0.3. Longer runs, and runs at the start or end of the clip, are left to the priors and the temporal terms. Without this, a keypoint that toggles between observed and missing pulls its limb toward the detection every time it reappears. The gap-filled array is used by Stages A and B; Stage 0, the hip seed and the static root read the array without gap-filling.

**Weights.** Stage A uses the body rows only, with

$$w_{i,j} = \omega_j\, c_{i,j}^{2}, \qquad \omega_j = \begin{cases} 0 & \text{knees and ankles } (j = 13, \dots, 16) \text{ and all rows } j \ge 17, \\ \omega_{\text{hip}} & \text{hips } (j = 11, 12), \\ 1 & \text{otherwise,} \end{cases}$$

with $\omega_{\text{hip}}$ = `hip_weight` = 1. The data terms square the weight, so a keypoint contributes in proportion to $c^4$: low-confidence detections are strongly suppressed, high-confidence ones are barely affected. The hand and head stages use $c$ directly (§5.5, §5.6).

### 3.3 Cameras and 2D detections

Each camera $v$ has an OpenCV calibration $K_v$, $D_v$ (5 coefficients) and a world-to-camera transform $x^{\text{cam}} = R_v x + T_v$; images are 1280×720. `utils._project_to_pixels` reproduces `cv2.projectPoints` (radial $k_1, k_2, k_3$ and tangential $p_1, p_2$ distortion) differentiably; a point less than 5 cm in front of the camera is marked invalid and contributes nothing. The 2D evidence is the RTMO COCO-17 keypoints $\hat u^v_{i,j}$ of the person in camera $v$, with scores $s^v_{i,j}$ (zero where the person is not detected). The RTMO arrays are indexed by position, not by their `fidx`.

---

## 4. Body model

SMPL-X, gender-neutral (`models/smplx/SMPLX_NEUTRAL.npz`), with 16 shape coefficients and 10 expression coefficients, full axis-angle hand poses (no PCA) and the flat hand as zero pose:

| Parameter | Size | Notes |
|---|---|---|
| `betas` $\beta$ | 16 | Shared by all frames. The 10 SMPLer-X coefficients are zero-padded. |
| `body_pose` $\theta_i$ | 63 | 21 joints × axis-angle, relative to the parent joint. |
| `global_orient` $\varphi_i$ | 3 | Root rotation, axis-angle, about the pelvis. |
| `transl` $t_i$ | 3 | Translation of the whole body: the pelvis lies at its rest-pose position $p_0(\beta)$ plus $t_i$. |
| `left_hand_pose`, `right_hand_pose` $h^L_i, h^R_i$ | 45 each | 15 finger joints × axis-angle. |
| `jaw_pose` $\psi_i$ | 3 | |
| `expression` $e_i$ | 10 | |
| `leye_pose`, `reye_pose` $\eta^L_i, \eta^R_i$ | 3 each | |

The model outputs 144 joints: 55 skeleton joints, 21 joints taken from vertices (nose, eyes, ears, feet, fingertips), the 51 inner face landmarks and the 17 contour landmarks. Two instances are built: one with batch size 1 (Stage 0, hip seed, diagnostics and output writing) and one with batch size $W = 32$ (static root and windowed stages), so that a whole window is evaluated in one forward pass.

The body-pose columns used below are (0-based): hips 0–5, spine1 6–8, knees 9–14, spine2 15–17, ankles 18–23, spine3 24–26, feet 27–32, neck 33–35, collars 36–41, head 42–44, shoulders 45–50, elbows 51–56, wrists 57–62.

---

## 5. Fitting method

Throughout, $R(\varphi)$ is the rotation matrix of an axis-angle vector, $R_6(\varphi) \in \mathbb{R}^6$ its first two columns (the continuous 6D representation), $\mathrm{sg}[\cdot]$ marks a quantity treated as a constant (no gradient), and $\mathrm{GMoF}_\rho$ is the Geman–McClure robustifier of §6.1.

### 5.1 Stage 0 — shape from bone lengths

**Rationale.** SMPLer-X's shape is a reasonable start, but its limb lengths can be off by several centimetres. During development, one participant's model arm was about 8 cm shorter than the triangulated arm, so the elbow could not be fitted whatever the pose. Segment lengths do not depend on the pose, so $\beta$ is fitted to them directly, before any pose fitting (`betas.py:refine_betas_bone_lengths`).

**Targets.** Three groups of segments are used: upper arm $\mathcal{P}_{\text{ua}} = \lbrace (5,7), (6,8)\rbrace$, forearm $\mathcal{P}_{\text{fa}} = \lbrace (7,9), (8,10)\rbrace$ and shoulder width $\mathcal{P}_{\text{sh}} = \lbrace (5,6)\rbrace$ (data rows). For a group $g$, the samples are all frames of the clip and all pairs $(a, b) \in \mathcal{P}_g$ with $c_{i,a} > 0.1$ and $c_{i,b} > 0.1$. The target $\hat\ell_g$ is the weighted median of the sample lengths $\lVert \hat x_{i,a} - \hat x_{i,b} \rVert$, with weights $\min(c_{i,a}, c_{i,b})$. Left and right samples are pooled into one target, because the SMPL-X shape space is left–right symmetric and cannot give the two arms different lengths. The weight of a group depends on the number $n_g$ of samples, not on the fraction of frames, since a robust median needs a few dozen samples:

$$w_g = \min\left(1, \frac{n_g}{50}\right).$$

A shoulder–hip "trunk" group is written but commented out in `BETAS_SEGMENTS`: hips are rarely triangulated in these sessions, and the few confident samples give a target that is biased short.

**Loss.** With $\ell_g(\beta)$ the mean length of the group's segments on the model at zero pose and $\beta_0$ the SMPLer-X shape,

$$L_0(\beta) = 1000 \sum_g w_g\, \mathrm{GMoF}_\rho\big(\ell_g(\beta) - \hat\ell_g\big) + 0.05\, \lVert P(\beta - \beta_0) \rVert^2 + 5\, \lVert (I - P)(\beta - \beta_0) \rVert^2 .$$

$P = QQ^\top$ projects onto the span of the length gradients at $\beta_0$, with $Q$ from the QR decomposition of $[\nabla_\beta \ell_g(\beta_0)]_g$. The shape can move freely along the (at most three) directions that the lengths constrain, while the remaining directions (girth: belly, neck), which no target constrains, are held at SMPLer-X's values.

**Optimization.** Three L-BFGS steps, with $\rho$ annealed geometrically from 0.15 m to 0.03 m (§6.1). A wide $\rho$ at the start lets a real but large discrepancy pull the fit; the tight final value lets a corrupt target saturate as an outlier instead of dragging the coupled shape directions. A group that ends more than $2 \times 0.03$ m from its target is reported as saturated. If no group has samples, or the result is not finite, $\beta_0$ is kept. The fitted $\beta$ is then fixed for all later stages.

### 5.2 Static root solve

**Rationale.** With the hips hidden, a per-frame root is placed by the shoulders, which lean over the table by several centimetres. Root position and spine bend are then not separable frame by frame, and a per-frame root drifts or jitters; during development one excursed by several metres during a detection dropout. When the hips are visible they barely move. So one root $(\varphi^\star, t^\star)$ is solved robustly for the whole sequence (`root.py:solve_static_root`).

**Hip seed** (`root.py:lift_hip_seed`). The solve needs hip evidence, but the hips are almost never triangulated: they are visible in at most one camera, rarely two. A single camera's 2D hip detection is, however, available in most frames, and its line of sight passes within a few millimetres of the true hip; only the depth along the ray is unknown. The seed recovers that depth from the two triangulated shoulders. It needs the calibration and RTMO.

1. **Camera gate.** Over the whole clip, the triangulated shoulders are projected into each camera and compared with its RTMO shoulders (score ≥ 0.3). A camera is used only if the median distance is at most 15 px. During development GB failed this check in all seven sessions checked.
2. **Distances.** For side $s$ with shoulder $a$, opposite shoulder $\bar a$ and hip $p$, the same-side and cross-side distances $L^{\text{same}}$, $L^{\text{cross}}$ are the confidence-weighted medians over the clip of $\lVert \hat x_{i,a} - \hat x_{i,p} \rVert$ and $\lVert \hat x_{i,\bar a} - \hat x_{i,p} \rVert$, when at least 20 frames have the three points observed; otherwise they are the rest-pose distances of the fitted shape.
3. **Lift.** In each frame of the solve window (below) with both shoulders observed, a hip detection with score ≥ 0.3 defines the ray $C_v + \lambda\, d$, with $C_v = -R_v^\top T_v$ and $d$ the unit direction of the undistorted pixel in world coordinates. The depth minimizes

   $$\big(\lVert C_v + \lambda d - \hat x_{i,a} \rVert - L^{\text{same}}\big)^2 + \big(\lVert C_v + \lambda d - \hat x_{i,\bar a} \rVert - L^{\text{cross}}\big)^2,$$

   solved by 8 Gauss–Newton iterations from the far intersection of the ray with the sphere of radius $L^{\text{same}}$ around $\hat x_{i,a}$ (or from the projection of $\hat x_{i,a}$ onto the ray if they do not intersect). The second distance also selects between the near and far intersections. Points with $\lambda > 0$ are kept, and in each frame the camera with the highest hip score wins.
4. **Pooling.** The per-frame points are reduced to one component-wise median point per side, consistent with the assumption of a static trunk over the window. It is written with confidence 0.5 into every window frame whose own hip confidence is lower.

The seed is used only by the static root solve; Stage A does not see it.

**Frames.** The pool is frames $[s_0, s_0 + n_0)$, with $s_0 = 0$ and $n_0 = 150$ in the shipped configuration (the whole clip if no count is set). Every $k$-th pool frame is used, with $k = \max(1, \min(30, \lfloor n_0 / 32 \rfloor))$ ($k = 4$, i.e. 38 frames, for $n_0 = 150$), keeping the set $\mathcal{F}$ of frames with at least one observed shoulder or hip. Each frame keeps its initial $\theta_i$ with the static legs (§5.3).

**Rigid reduction.** With $\theta_i$ fixed, $(\varphi, t)$ only moves the posed skeleton rigidly about the rest-pose pelvis $p_0(\beta)$:

$$x_{i,j}(\varphi, t) = R(\varphi)\big(x^0_{i,j} - p_0\big) + p_0 + t,$$

where $x^0_{i,j}$ are the joints posed with $\theta_i$ at zero root. They are computed once, so the optimization never runs the body model.

**Loss.** With $\mathcal{T} = \lbrace 5, 6, 11, 12\rbrace$ (shoulders and hips) and $w_{i,j} = c_{i,j}^2$:

$$L_{3D} = \frac{100^2}{|\mathcal{F}|} \sum_{i \in \mathcal{F}} \sum_{j \in \mathcal{T}} w_{i,j}^2\, \mathrm{GMoF}_{\rho_3}\big(\lVert \hat x_{i,j} - x_{i,j} \rVert\big),$$

$$L_{2D} = \frac{100^2}{|\mathcal{F}|} \sum_v \sum_{i \in \mathcal{F}} \sum_{j=0}^{16} \frac{\big(\gamma^v_{i,j}\, m_j\big)^2}{f_v^2} \sum_{k=1}^{2} \mathrm{GMoF}_{\rho_2}\big(\hat u^v_{i,j,k} - \pi_v(x_{i,j})_k\big), \qquad \gamma^v_{i,j} = s^v_{i,j}\, [s^v_{i,j} \ge 0.3],$$

$$L_{\text{anc}} = 3\, \lVert R_6(\varphi) - R_6(\varphi_0) \rVert^2 + 3\, \lVert t - t_0 \rVert^2 .$$

$\pi_v$ is the projection of §3.3, $f_v$ the focal length $K_v[0,0]$, and the sum runs over every camera with an RTMO file (including those left out of the hip seed). The joint weights $m_j$ let the hips (2.0) set the pelvis position, through the rays of two or more cameras, and the knees and ankles (1.0), which hang from the frozen legs, set its pitch. The shoulders weigh 1.0, the nose, eyes and ears 0.1 (they move with the neck), the elbows and wrists 0.05 (arm motion must not tilt the root). $(\varphi_0, t_0)$ is the component-wise median of the initial roots of $\mathcal{F}$, with $\varphi$ unwrapped first (§6.3). The anchor is light because the initial root is itself inconsistent with the triangulated shoulders; it only settles the directions the data leave free.

**Optimization.** Three L-BFGS steps on $\mathrm{cap}(L_{3D}) + \mathrm{cap}(L_{2D}) + \mathrm{cap}(L_{\text{anc}})$ (§7), with $\rho_3$ annealed from 0.20 m to 0.05 m and $\rho_2$ from 200 px to 50 px. The initial pelvis is typically far from the hips, beyond the reach of a fine $\rho$; the coarse start pulls it in, and the fine end turns transient leans back into outliers. When the GB leg pose and calibration are available, the hips are re-aligned to the solved root (§5.3), the root is solved once more with the corrected legs, which enter its knee and ankle terms, and the hips are re-aligned to the final root.

**Free or frozen root.** By default the static root is the starting point of every frame and the target of a stiff anchor in Stage A (§5.4), so the pelvis can follow the data by a few centimetres. If instead the root is frozen (`freeze_root: true`), Stage A keeps it fixed and the spine carries all trunk motion. The root is then solved once more after Stage A on the fitted poses (`main.py`, root refit), and if it moved by more than 0.5° or 5 mm, the legs are re-aligned and Stage A is re-run from its own result. If the static solve is disabled (`solve_static_root: false`), the per-frame SMPLer-X root is used as start and anchor target.

### 5.3 Static legs

The 18 leg values of $\theta$ (hips, knees and ankles) are not fitted (`legs.py`). Only GB sees the legs, and its own SMPLer-X estimate articulates them well and is nearly constant over a clip (per-value standard deviation of about 2° during development). The legs are set to the component-wise median of GB's `body_pose` over the frames where the person is detected; `body_pose` is parent-relative, so it transfers without a camera transform.

**Re-alignment.** SMPLer-X's hip angles are relative to its own pelvis estimate, which resolves the seated ambiguity between pelvis pitch and hip flexion differently from the solved root (by 40–47° on `005013/lego_task` during development). Pasting them under another pelvis would rotate the whole lower body by the difference. Instead, each hip rotation $H$ is transported so that the thigh keeps the world orientation GB saw:

$$H' = D\, H, \qquad D = R(\varphi^\star)^\top\, R_{GB}^\top\, R(\varphi_{GB}),$$

with $R_{GB}$ the GB world-to-camera rotation and $\varphi_{GB}$ the median GB SMPLer-X root (camera frame). Knees and ankles are relative to the thigh and are left unchanged.

**Fallback.** Without the GB estimate, only the flexion ($x$ rotation) of the hips and knees is set, to a template of −1.1 rad and 1.3 rad (`cvars.SEATED_LEGS`); the other 14 leg values keep the per-frame SMPLer-X fusion values. Without the GB calibration, the GB legs are used without re-alignment.

In all cases the leg values get zero gradient in Stage A, are not optimized by the later stages, and get the strongest smoothing in Stage C. The two foot joints (columns 27–32) are not part of the leg values: no keypoint depends on them, so only the pose prior, the stillness anchor and the temporal terms of Stage A act on them.

### 5.4 Stage A — windowed body fit

**Why windows.** A per-frame fit with a temporal term pulls frame $i$ toward the already-fitted frame $i-1$: the constraint is one-sided, and a poorly observed frame inherits whatever its predecessor did. Here $W = 32$ consecutive frames are optimized jointly in one batched forward pass, with velocity and acceleration terms between free variables, so a poorly observed frame is interpolated from its neighbours on both sides (`body.py`).

**Windows.** Consecutive windows overlap by $O = 8$ frames and start at frames 0, 24, 48, … The first window commits all its frames. Each later window re-solves its first 8 frames, pinned by the boundary term to the values already committed, and commits the others. The last window is padded to $W$ frames by repeating its last frame with zero data weight; padded frames are not committed. With an overlap of at least two frames, the boundary term matches both value and slope across the seam.

**Variables.** $\theta_i$ (the leg values are frozen by zeroing their gradient) and, with a free root, $\varphi_i$ and $t_i$. $\beta$ is fixed.

**Loss.** For one window, with every term capped (§7):

$$L_A = L_{\text{data}} + L_{\text{prior}} + L_{\text{vel}} + L_{\text{acc}} + L_{\text{root}} + L_{\text{cons}} + L_{\text{still}} + L_{\text{bnd}},$$

$$L_{\text{data}} = \frac{s_d^2}{W} \sum_{i=1}^{W} \sum_{j=0}^{16} w_{i,j}^2 \sum_{k \in \lbrace x,y,z\rbrace } \mathrm{GMoF}_{0.25}\big(\hat x_{i,j,k} - x_{i,j,k}\big),$$

$$L_{\text{prior}} = \frac{1}{W} \sum_i \Big( 0.5\, E_{\text{GMM}}(\theta_i) + 0.3\, E_{\text{angle}}(\theta_i) + 0.1\, \lVert \theta_i^{\text{head}} - \theta_i^{\text{neck}} \rVert^2 \Big),$$

$$L_{\text{vel}} = s_t \big( 20\, D_1(\theta) + 60\, D_1(t) + 60\, D_1(R_6(\varphi)) \big), \qquad L_{\text{acc}} = s_t \big( 70\, D_2(\theta) + 120\, D_2(t) + 350\, D_2(R_6(\varphi)) \big),$$

$$L_{\text{root}} = 2000 \Big( \frac{1}{W} \sum_i \lVert \tilde\varphi_i - \varphi^\star \rVert^2 + \frac{1}{W} \sum_i \lVert t_i - t^\star \rVert^2 \Big),$$

$$L_{\text{cons}} = \frac{20}{W} \sum_i g_i\, \lVert R_6(\varphi_i) - \bar R_6 \rVert^2, \qquad g_i = \max\Big(0, 1 - \frac{n_i}{n_W}\Big), \qquad \bar R_6 = \sum_i \frac{n_i}{\sum_{i'} n_{i'}}\, \mathrm{sg}\big[R_6(\varphi_i)\big],$$

$$L_{\text{still}} = \frac{15}{W} \sum_i \sum_{d=1}^{63} m_d \big(\theta_{i,d} - \bar\theta_d\big)^2, \qquad \bar\theta = \mathrm{sg}\Big[\frac{1}{W} \sum_i \theta_i\Big],$$

$$L_{\text{bnd}} = 1000 \sum_{i \in \mathcal{O}} \Big( \lVert \theta_i - \theta'_i \rVert^2 + \lVert \tilde\varphi_i - \tilde\varphi'_i \rVert^2 + \lVert t_i - t'_i \rVert^2 \Big).$$

- $w_{i,j}$ are the weights of §3.2, $E_{\text{GMM}}$ and $E_{\text{angle}}$ the priors of §6.2, and $D_1$, $D_2$ the difference operators of §6.3. The data term applies the robustifier to each coordinate separately.
- **Schedule.** Each window is solved in three sub-stages of 10 L-BFGS steps, with $(s_d, s_t) = (100, 2), (150, 1), (200, 0.5)$: smooth and regularized first, then data-driven. Acceleration is weighted more than velocity, so fast but smooth motion is not damped, only jitter.
- **Cervical sharing.** The last prior term makes the neck and head share their bend. It prevents both a kink at a single joint and opposite twists of the two joints, which pinch the neck mesh. It is deliberately not coupled to the spine, which would pull the chest forward.
- **Root anchor.** $(\varphi^\star, t^\star)$ is the static root of §5.2 and $\tilde\varphi$ the unwrapped orientation (§6.3). In rad² and m², the anchor costs 0.2 for 1 cm and 5 for 5 cm, against data terms of order 40–90: the root follows the data by a couple of centimetres and is stiff beyond about 5 cm. When a frame loses its data, the anchor is the only term left on $t_i$, so the root returns to the static solve instead of drifting.
- **Orientation consensus.** $n_i$ is the number of observed body keypoints in frame $i$ (rows with $w_{i,j} > 0$) and $n_W$ the number observed anywhere in the window. The gate $g_i$ is 0 for a fully observed frame and grows as keypoints drop out; the target is the observation-weighted mean orientation, treated as a constant. Poorly observed frames are pulled toward the well-observed ones, never the reverse.
- **Stillness.** The acceleration term penalizes change, not position, so a small steady wobble survives it. The stillness anchor pins $\theta$ to the window's mean pose, treated as a constant. Its mask $m_d$ is 0 for the neck and head, which their own 3D data should place, and 1 elsewhere. With a frozen root the spine is masked too, because it then carries all trunk motion. With a free root, pinning the spine is what removes the ambiguity between root and spine, which could otherwise explain the same shoulder motion twice.
- **Boundary.** $\mathcal{O}$ is the set of overlap frames and $(\theta', \tilde\varphi', t')$ their committed values.

**Diagnostics.** For each window, the log reports the mean 3D error of the observed body keypoints on the committed frames, and at the end the mean over all frames and the mean squared acceleration of the output (`[stageA] output accel`). A steady error with lower acceleration means that jitter was removed, not motion damped.

### 5.5 Stage B — hands

The root and the body stay at their Stage A values, except the 18 shoulder, elbow and wrist values $\theta^{\text{arm}}$, which are refined with the two hand poses so that the arm can bring each hand onto its keypoints (`hands.py`). Per window, with every term capped:

$$\begin{aligned}
L_H ={} & \frac{50^2}{W} \sum_i \sum_j \big(\omega^H_{i,j}\big)^2\, \mathrm{GMoF}_\rho\big(\lVert \hat x_{i,j} - x_{i,j} \rVert\big) + 0.8^2 \sum_{s \in \lbrace L,R\rbrace } \frac{1}{W} \sum_i \lVert h^s_i - \hat h^s_i \rVert^2 + 0.1^2 \sum_{s} \sum_i \lVert h^s_i \rVert^2 \\
& + \frac{0.5}{W} \sum_i \lVert \theta^{\text{arm}}_i - \theta^{\text{arm},A}_i \rVert^2 + 5 \sum_{y} D_1(y) + 15 \sum_{y} D_2(y) + L_{\text{bnd}}, \qquad y \in \lbrace h^L, h^R, \theta^{\text{arm}}\rbrace.
\end{aligned}$$

- $\omega^H_{i,j} = c_{i,j}$ for the 42 hand rows and $2 c_{i,j}$ for the elbows and wrists (rows 7–10), so that the four arm points are not outvoted by the 40 finger points; 0 elsewhere.
- $\hat h^s_i$ is the WiLoR MANO pose of the hand file (fused across views by `mano_triangulation.py`), or zero (the flat hand) where there is none. It is also the starting point.
- $\theta^{\text{arm},A}$ is the Stage A value; $L_{\text{bnd}}$ pins the overlap frames of $h^L$, $h^R$ and $\theta^{\text{arm}}$ as in Stage A.
- 15 L-BFGS steps per window, $\rho$ annealed from 0.15 m to 0.05 m. The stage is skipped if there are no hand, elbow or wrist keypoints and no WiLoR poses. An arm-only placement phase before this solve exists in the code but is disabled.

### 5.6 Stage B — head

The root and the body stay fixed, except the neck and head values $\theta^{nh}$ (6), which are refined with the jaw, the expression and the eyes (`head.py`).

**Landmarks on the surface.** The 51 inner landmarks move with jaw and expression, which fixed model joints do not. They are interpolated on the mesh with the barycentric embedding of the SMPL-X model file:

$$m_l(\Theta_i) = \sum_{k=1}^{3} b_{l,k}\, v_{F_l,k}(\Theta_i), \qquad l = 1, \dots, 51,$$

where $F_l$ is the landmark's triangle (`lmk_faces_idx`), $b_{l,k}$ its barycentric coordinates (`lmk_bary_coords`), and $m_l$ is compared with data row $75 + l$. The contour is not used. The landmarks lie roughly on one plane and leave the skull's rotation about it loose; the nose, eyes and ears fix it. Triangulated ears can carry biases of several centimetres; at the same weight as the nose and eyes they would impose a skull rotation against the 51 landmarks, so they get a lower weight and a fixed, tight robustifier, and a biased ear saturates as an outlier.

**Loss.** Per window, with every term capped:

$$L_{\text{face}} = \frac{60^2}{W} \sum_i \sum_{l=1}^{51} c_{i,75+l}^2\, \mathrm{GMoF}_\rho\big(\lVert \hat x_{i,75+l} - m_l \rVert\big), \qquad L_{\text{kp}} = \frac{1}{W} \sum_i \sum_{j=0}^{4} c_{i,j}^2\, k_j^2\, \mathrm{GMoF}_{\rho_j}\big(\lVert \hat x_{i,j} - x_{i,j} \rVert\big),$$

$$L_{\text{reg}} = \frac{0.1^2}{W} \sum_i \lVert \theta^{nh}_i \rVert^2 + \frac{0.1}{W} \sum_i \lVert \theta^{\text{head}}_i - \theta^{\text{neck}}_i \rVert^2 + \frac{0.1}{W} \sum_i \lVert \theta^{nh}_i - \theta^{nh,A}_i \rVert^2 + 1^2 \sum_i \lVert \psi_i \rVert^2 + \frac{1^2}{W} \sum_i \lVert e_i \rVert^2 + \frac{1^2}{W} \sum_i \big( \lVert \eta^L_i \rVert^2 + \lVert \eta^R_i \rVert^2 \big),$$

$$L_{\text{head}} = L_{\text{face}} + L_{\text{kp}} + L_{\text{reg}} + 5 \sum_y D_1(y) + 15 \sum_y D_2(y) + L_{\text{bnd}}, \qquad y \in \lbrace \theta^{nh}, \psi, e, \eta^L, \eta^R\rbrace.$$

- $k = (10, 10, 10, 2, 2)$ for nose, left/right eye, left/right ear. $\rho_j$ is the annealed $\rho$ for the nose and eyes, and a fixed 0.02 m for the ears.
- The regularizers are, in order: neutral neck and head, cervical sharing (as in Stage A), anchor to the Stage A value $\theta^{nh,A}$, and L2 priors on jaw, expression and eyes.
- The neck and head start from Stage A; jaw, expression and eyes start from zero. 25 L-BFGS steps per window, $\rho$ annealed from 0.20 m to 0.05 m (the face starts several centimetres off, where a fine $\rho$ would starve the gradient). The stage is skipped if there are no face landmarks and no nose, eye or ear keypoints.

### 5.7 Stage C — whole-sequence smoothing

After the windowed stages, every trajectory is smoothed once more over the whole sequence, without windows and therefore without seams (`smoothing.py`). Each channel $y \in \mathbb{R}^N$ (one parameter over time) is replaced by the Whittaker–Eilers smoother

$$x^\star = \arg\min_x \sum_i (x_i - y_i)^2 + \lambda \sum_i (x_{i+1} - 2x_i + x_{i-1})^2 \quad\Longleftrightarrow\quad (I + \lambda\, \Delta^\top \Delta)\, x^\star = y,$$

with $\Delta \in \mathbb{R}^{(N-2) \times N}$ the second-difference matrix. The system is pentadiagonal and positive definite, and is solved directly (`scipy.linalg.solveh_banded`) for all channels of a group at once. The smoother is non-causal, so it has no phase lag; since the mesh is a function of the parameters, smoothing the parameters smooths the mesh. As a rule of thumb, the perceived cut-off scales as $\lambda^{-1/4}$ of the Nyquist frequency.

| Trajectory | $\lambda$ |
|---|---|
| `body_pose` | 50 |
| leg values of `body_pose` (re-smoothed from the unsmoothed trajectory) | 1000 |
| `global_orient` (unwrapped first, §6.3) | 200 |
| `transl` | 200 |
| hand poses | 20 |
| jaw, expression, eyes | 20 |

---

## 6. Robustifier, priors and temporal terms

### 6.1 Robustifier

Every data term uses the Geman–McClure function

$$\mathrm{GMoF}_\rho(r) = \frac{\rho^2\, r^2}{r^2 + \rho^2},$$

which is quadratic for $|r| \ll \rho$ and saturates at $\rho^2$, so that a single outlier keypoint has bounded influence. It is applied to each coordinate of the residual in Stage A and in the 2D term of the static root, and to the Euclidean norm of the residual elsewhere (Stage 0 applies it to the length difference). Where $\rho$ is annealed over $K$ L-BFGS steps, step $k = 0, \dots, K-1$ uses

$$\rho_k = \rho_0 \left(\frac{\rho_1}{\rho_0}\right)^{k/(K-1)} .$$

| Stage | $\rho$ |
|---|---|
| Stage 0 | 0.15 → 0.03 m |
| Static root, 3D | 0.20 → 0.05 m |
| Static root, 2D | 200 → 50 px |
| Stage A | 0.25 m, fixed |
| Hands | 0.15 → 0.05 m |
| Head: landmarks, nose, eyes | 0.20 → 0.05 m |
| Head: ears | 0.02 m, fixed |

### 6.2 Priors

**GMM body-pose prior** (`prior.py:MaxMixturePrior`). An 8-component Gaussian mixture over the 69-D SMPL body pose, from SMPLify (`priors/gmm_08.pkl`). The SMPL-X body pose has 63 values (SMPL's two hand joints are part of the hand poses), so it is zero-padded to $\tilde\theta = [\theta; 0_6]$. The prior is the negative log-likelihood of the best component (max-mixture approximation, as in SMPLify):

$$E_{\text{GMM}}(\theta) = \min_{k} \Big[ \tfrac{1}{2} (\tilde\theta - \mu_k)^\top \Sigma_k^{-1} (\tilde\theta - \mu_k) - \log w_k + \tfrac{1}{2} \log \frac{|\Sigma_k|}{\min_{k'} |\Sigma_{k'}|} \Big] + \tfrac{69}{2} \log 2\pi .$$

**Angle prior** (`prior.py:SMPLifyAnglePrior`, from SMPLify). An exponential barrier against hyper-extension of the elbows and knees:

$$E_{\text{angle}}(\theta) = \sum_{(d, \sigma)} \exp(\sigma\, \theta_d)^2, \qquad (d, \sigma) \in \lbrace (52, +1), (55, -1), (9, -1), (12, -1)\rbrace,$$

i.e. the $y$ rotation of the left and right elbows and the $x$ rotation of the left and right knees. The knees are frozen in Stage A, so only the elbow terms act there.

**L2 priors** (`prior.py:L2Prior`) return $\sum y^2$ over all frames and components of the window; they are used for the hand poses and the jaw. The expression and eye terms of §5.6 are written directly in `head.py`, as means over the frames.

### 6.3 Temporal terms and rotations

For a trajectory $x_1, \dots, x_W$ over a window,

$$D_1(x) = \frac{1}{W-1} \sum_{i=1}^{W-1} \lVert x_{i+1} - x_i \rVert^2, \qquad D_2(x) = \frac{1}{W-2} \sum_{i=2}^{W-1} \lVert x_{i+1} - 2x_i + x_{i-1} \rVert^2 .$$

**Rotations.** An axis-angle vector is ambiguous: $(\vartheta + 2\pi m)\, \hat k$ is the same rotation for every integer $m$, and the principal vector jumps when the angle crosses $\pi$. Two remedies are used:

- the velocity and acceleration of $\varphi$ are measured on $R_6(\varphi)$, which is continuous in the rotation and has no wrap;
- the root anchor, the boundary term and Stage C use the **unwrapped** trajectory $\tilde\varphi$, where each frame is replaced by the $2\pi$-equivalent vector nearest to the previous (already unwrapped) frame, with $m \in \lbrace -2, \dots, 2\rbrace$ (`_common.py:_aa_unwrap`). The integer $m$ is chosen without gradient, and the gradient flows through the unwrapped vector $(\vartheta + 2\pi m)\, \hat k$.

The saved `global_orient` is unwrapped in the same way along the whole sequence (`utils.aa_nearest`), so consecutive frames are continuous.

---

## 7. Optimization mechanics

| Solve | L-BFGS steps | Iterations per step (max) |
|---|---|---|
| Stage 0 | 3 | 20 |
| Static root, per solve | 3 | 20 |
| Stage A, per window | 3 sub-stages × 10 | 10 |
| Hands, per window | 15 | 12 |
| Head, per window | 25 | 10 |

- **Optimizer.** `torch.optim.LBFGS` with learning rate 1 and strong-Wolfe line search, created anew for every solve, window and sub-stage.
- **Keep-best** (static root, Stage A sub-stages, hands, head). The parameters are saved before every step and paired with the loss that L-BFGS returns, which is the loss before the step. A non-finite loss or parameter ends the stage. At the end, the final state is evaluated once more and kept only if it is finite and no worse than the best saved state; otherwise the best state is restored. Stage 0 only checks that its result is finite.
- **Loss caps** (static root and windowed stages, `_common.py:_cap`). Each term above $10^5$ is multiplied by $10^5 / L$, which keeps its gradient direction, so that a spike (e.g. the GMM prior far outside its support) stays finite and the line search can reject the step.
- **Gradient clipping** to norm 10 after every backward pass of the windowed stages.
- **Determinism.** Seeds are fixed (42) and PyTorch's deterministic algorithms are requested with `warn_only`. Some CUDA operations used here have no deterministic implementation (e.g. `median` with indices, `cumsum`, the backward pass of `index_select`), so results can differ slightly from run to run.

---

## 8. Relation to SMPLify-X

The repository started as a fork of [smplifyx-skeleton](https://github.com/cseeyangchen/smplifyx-skeleton), which adapts [SMPLify-X](https://github.com/vchoutas/smplify-x) to 3D skeleton input. It keeps the SMPL-X model, the robustifier, the GMM and angle priors of SMPLify, L-BFGS, and the idea of a joint map between model and data. It no longer contains the upstream per-frame optimization. `fitting.py` (per-frame loss and fitting loop) and `optimizers/` (a custom L-BFGS, replaced by `torch.optim.LBFGS`) were removed in commit `842e308`, when the single-file `temporal_window.py` was split into the `temporal_window/` package; `cmd_parser.py` had already been rewritten without the staged loss-weight schedules of the per-frame fit. VPoser and the collision term of SMPLify-X are not used, and 2D keypoints enter only the static root solve (§5.2).

Leftovers that do not affect the fit:

- the `ADT` loader in `data_parser.py`, which does not work with the current `main.py`;
- the `use_vposer`, `expr_prior_type`, `shape_prior_type` and `interpenetration` keys (README §3.3);
- the submodule pointers in `dependencies/`;
- the images in `log/sil_vis/`, which no current code writes;
- the `--use-mamma` flag of `fitter_pipeline.py` and the matching code paths in `main.py`, for an optional reference that is no longer part of the pipeline (README §7.2).

---

## 9. Limitations and known issues

See README §7.
