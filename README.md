# smplifyx-skeleton — SMPL-X fitting stage of the UBInteract 3D pipeline

This repository is a fork of **[smplifyx-skeleton](https://github.com/cseeyangchen/smplifyx-skeleton)** (SMPLify-X adapted to 3D skeleton input), itself based on **[SMPLify-X](https://github.com/vchoutas/smplify-x)** (Pavlakos et al., *"Expressive Body Capture: 3D Hands, Face, and Body from a Single Image"*, CVPR 2019). It runs as the **SMPL-X fitting stage** of the UBInteract multi-camera 3D reconstruction pipeline: after the MKER triangulation stage, it turns the triangulated 3D keypoints into one **SMPL-X** parameter set (body, hands and face) per person and frame. The recordings show two people seated at a table, filmed by six calibrated cameras. The per-frame optimizer of the upstream projects has been replaced by a **batched, sliding-window temporal fit** designed for this seated setting.

For every session, activity and person it:

1. loads the triangulated 3D keypoints (17 body, 2 × 21 hand, 68 face) and the fused SMPLer-X estimate used as initialization,
2. fits the body shape once, from the observed bone lengths,
3. holds the legs at the seated pose seen by the back camera and solves one static root (pelvis position and orientation) from the 3D shoulders, a hip estimate lifted from 2D, and multi-view 2D detections,
4. fits body pose and root over the whole sequence in overlapping 32-frame windows, then refines hands and head the same way,
5. smooths every parameter trajectory over the whole sequence,
6. writes the SMPL-X parameters of every frame to a JSON-lines file (and optionally one mesh per frame).

| Path | Purpose |
|---|---|
| [`fitter_pipeline.py`](fitter_pipeline.py) | **Entry point.** Finds every (session, activity, person) with triangulation results and fits it. |
| [`../run_fitting.py`](../run_fitting.py) | Batch runner (in the parent `scripts/` folder): runs `fitter_pipeline.py` over many sessions, packed onto idle GPUs, each job in its own docker container (§3.2). |
| [`main.py`](main.py) | Fit of one sequence: loading, order of the stages, output writing. Called in-process by `fitter_pipeline.py`. |
| [`temporal_window/`](temporal_window/) | The optimization, one module per stage: `betas`, `legs`, `root`, `body`, `hands`, `head`, `smoothing`. `_common` holds the window geometry and shared helpers. |
| [`cmd_parser.py`](cmd_parser.py), [`cfg_files/`](cfg_files/) | Configuration schema and configuration file. (`cfg_files/info.txt` and `idx_mapping.txt` are joint-index notes for the upstream ADT format.) |
| [`data_parser.py`](data_parser.py) | `CustomDataset`, the loader for this dataset. (The `ADT` loader comes from the upstream fork and does not work with the current `main.py`.) |
| [`cvars.py`](cvars.py), [`prior.py`](prior.py), [`utils.py`](utils.py) | Keypoint pre-processing constants and seated leg template; GMM, angle and L2 priors; joint mapper, axis-angle unwrapping and camera projection. |
| [`visualization/`](visualization/) | Viewers (§6). |
| [`DOCUMENTATION.md`](DOCUMENTATION.md) | Technical description of the method (rationale and equations), for the project report. |

**Contents:** [1. Installation](#1-installation) · [2. Data layout](#2-data-layout) · [3. Usage](#3-usage) · [4. Method](#4-method) · [5. Outputs](#5-outputs) · [6. Visualization](#6-visualization) · [7. Limitations and known issues](#7-limitations-and-known-issues) · [8. Citation](#8-citation)

---

## 1. Installation

The repository is a submodule of UBInteract, at `3D_reconstruction/scripts/smplifyx-skeleton`, and reads its data from `../../resources/` (§2).

```bash
git clone git@github.com:NikoPicello/smplifyx-skeleton.git
cd smplifyx-skeleton
```

Tested with Python 3.12, PyTorch 2.11 (CUDA 13.0), `smplx` 0.1.28 and NumPy 2.4. A conda environment is recommended:

```bash
conda create --name fitter python=3.12
conda activate fitter

pip install torch                      # pick the build matching your CUDA version
pip install numpy scipy opencv-python configargparse pyyaml smplx trimesh
pip install viser tyro imageio imageio-ffmpeg tqdm matplotlib    # visualization tools only
```

`smplx` is the PyPI package. The `dependencies/` folder holds only submodule pointers left from the upstream fork (`smplx`, `human_body_prior`, `torch-mesh-isect`; there is no `.gitmodules` for them). The current fit does not use them: nvdiffrast, VPoser and torch-mesh-isect are not needed.

### Body model and prior

Download `models_smplx_v1_1.zip` from the [SMPL-X website](https://smpl-x.is.tue.mpg.de/) (under the SMPL-X license) and unzip it so that `models/smplx/SMPLX_NEUTRAL.npz` exists (`models/` is git-ignored). Only the neutral `.npz` is used: `fitter_pipeline.py` always fits the neutral model, and the head stage reads the face-landmark embedding (`lmk_faces_idx`, `lmk_bary_coords`) from that file.

The GMM body-pose prior of SMPLify, `priors/gmm_08.pkl`, is part of the repository.

### GPU

The fit runs on the default CUDA device; pick it with `CUDA_VISIBLE_DEVICES`. With `use_cuda: true` (the default) the run aborts if CUDA is not available. Both people of an activity are fitted at the same time on that device (§3.1).

---

## 2. Data layout

Paths are resolved from the repository location: the scripts read and write `../../resources/`, i.e. `3D_reconstruction/resources/`.

```text
3D_reconstruction/
├── resources/
│   ├── all_sessions/<sid>/
│   │   ├── session_data.txt                    # 2nd line: calib_date=YYYYMMDD
│   │   └── <activity>/                         # the fit only lists these folders (vis_fit_on_video.py reads GF.mp4, GB.mp4)
│   ├── calibs/<calib_date>/                    # GC.yml HC.yml Z1.yml Z2.yml N1.yml N2.yml
│   ├── triangulation_results/<sid>/<activity>/p<0|1>/
│   │   └── body.npy  face.npy  left_hand.npy  right_hand.npy  smpl.npy
│   ├── rtmo_results/<sid>/<activity>/<camera>_rtmo.npy             # optional
│   ├── smpler_results/<sid>/<activity>/GB_smplx.npy                # optional
│   └── fit_results/                                                # output (§5)
└── scripts/
    ├── MKER/scripts/triangulation/             # writes triangulation_results/
    ├── run_fitting.py                          # batch runner of this stage (§3.2)
    └── smplifyx-skeleton/                      # this repository
```

- **`<sid>`** is a 6-digit session id (e.g. `005013`). **`<activity>`** is one of `animals_task`, `gaze_task`, `ghost_task`, `lego_task`, `talk_task`. **`p0`/`p1`** are the two participants, as numbered by the triangulation stage.
- **`session_data.txt`** must contain the calibration date on its second line, as `calib_date=YYYYMMDD`. This selects the folder under `resources/calibs/`.
- **Cameras.** Calibration files and videos use different names for the same camera. The mapping is hard-coded in `fitter_pipeline.py` and `visualization/vis_fit_on_video.py` (`cam_map`):

  | Calibration file | Camera |
  |---|---|
  | `GC.yml` | `GB` |
  | `HC.yml` | `GF` |
  | `Z1.yml` | `FC1` |
  | `Z2.yml` | `FC2` |
  | `N1.yml` | `HA1` |
  | `N2.yml` | `HA2` |

  Each file is an OpenCV `FileStorage` with `K`, `D` and the world-to-camera `R`, `T`; the image size is taken as 1280×720. Any other file in the calibration folder stops the run with a `KeyError`. If the folder does not exist, the fit runs without cameras (§2.1).
- The triangulated keypoints and the output share the calibration's world frame; units are metres.

### 2.1 Inputs

| File | Written by | Content read by the fit | Used in |
|---|---|---|---|
| `body.npy` | `MKER/scripts/triangulation/body_triangulation.py` (RTMO) | per frame: `kpts_3d` (17, 3), `confidence` (17,), COCO-17 order | shape, root, Stages A and B |
| `face.npy` | `face_triangulation.py` (3DDFA-V3) | per frame: `kpts_3d` (68, 3), `confidence` (68,), 68-point order | head stage |
| `left_hand.npy`, `right_hand.npy` | `mano_triangulation.py` (WiLoR) | per frame: `kpts_3d` (21, 3), `confidence` (21,), `hand_pose` (45,) MANO axis-angle or `None` | hand stage |
| `smpl.npy` | `smpler_fusion.py` (SMPLer-X) | per frame: `body_pose` (63,), `global_orient` (3,), `transl` (3,); top-level `betas` (10,) | initialization |
| `<camera>_rtmo.npy` | `mmpose/rtmo_pipeline.py` | per frame: `{person_id: {keypoints (17, 2), keypoint_scores (17,)}}` | static root, hip seed |
| `GB_smplx.npy` | `MKER/smpler_pipeline.py` | per frame: `{person_id: {body_pose (21, 3), global_orient (1, 3)}}` from the GB camera | static legs |

- The four triangulation files and `smpl.npy` are dicts keyed by integer frame index (string keys hold metadata and are ignored). The loader takes the integer keys in the order they are stored, without sorting them or checking for gaps, so every file must hold every frame `0 … T−1` in order, which the triangulation stage does. The output frame index is therefore the video frame index.
- **All five files are required** for each person; a missing one stops the run (§3.1). This happens for an activity whose hand triangulation or fusion has not run yet, and for a person with a hand that was never triangulated (`mano_triangulation.py` writes no file for it).
- Without RTMO or without the calibration, the static root is solved from 3D only and the hip seed is skipped. Without `GB_smplx.npy`, the legs use a fixed seated template; without the GB calibration, the GB leg pose is used as is, without re-alignment to the solved root (§4.4).
- `sam_results/` is not read by the fit (`fitter_pipeline.py` passes its path on, but `main.py` ignores it); it is used upstream, by the body triangulation.
- The RTMO arrays are indexed by position, not by their `fidx` (§7.1).

### 2.2 Keypoint layout

The loader concatenates the four keypoint files into one array of 127 rows per frame, `[x, y, z, confidence]`. For the body and hand rows (0–58), `JointMapper` (`utils.py`) reorders the SMPL-X joints the same way, so model row *i* and data row *i* are the same point:

| Rows | Points | SMPL-X counterpart | Fitted in |
|---|---|---|---|
| 0–16 | COCO-17: nose, L/R eye, L/R ear, L/R shoulder, L/R elbow, L/R wrist, L/R hip, L/R knee, L/R ankle | joints 55, 57, 56, 59, 58, 16–21, 1, 2, 4, 5, 7, 8 | shape, root, Stage A; elbows and wrists also in the hand stage, nose, eyes and ears in the head stage |
| 17–37 | left hand: wrist, then thumb, index, middle, ring, pinky (4 points each, base to tip) | wrist 20, finger joints 25–39, fingertips 66–70 | hand stage |
| 38–58 | right hand, same order | wrist 21, finger joints 40–54, fingertips 71–75 | hand stage |
| 59–75 | face contour (68-point indices 0–16) | — | not fitted |
| 76–126 | brows, nose, eyes, mouth (68-point indices 17–67) | points on the mesh surface (§4.8) | head stage |

- The face rows of `JointMapper` do not line up with the data rows (§7.2). The fit does not use them: the head stage computes the 51 landmarks on the mesh surface itself.
- The body wrists (rows 9, 10) are replaced by the wrist of the hand files (rows 17, 38) whenever the latter is observed; otherwise the hand wrist is copied from the body. Stage 0 (forearm length) and Stage A therefore also use the hand-file wrist where it exists.
- Points with a NaN coordinate or a non-positive confidence are set to zero and count as missing.

---

## 3. Usage

### 3.1 Single run — `fitter_pipeline.py`

Run from the repository root (`models/` and `priors/` are relative to the working directory):

```bash
conda activate fitter

# one activity of one session, on GPU 0
CUDA_VISIBLE_DEVICES=0 python fitter_pipeline.py -c cfg_files/fit_smplx_final.yaml --sid 005013 --activities lego_task

# quick test on the first 300 frames
CUDA_VISIBLE_DEVICES=0 python fitter_pipeline.py -c cfg_files/fit_smplx_final.yaml --sid 005013 --activities lego_task --max-frames 300

# every session in resources/all_sessions, all activities
CUDA_VISIBLE_DEVICES=0 python fitter_pipeline.py -c cfg_files/fit_smplx_final.yaml
```

| Flag | Default | Description |
|---|---|---|
| `-c`, `--config` | *required* | Configuration file, named `fit_smplx_<X>.yaml` (§3.3). |
| `--sid` | `all` | Session to process. Matched as a **substring** of the folder names in `resources/all_sessions/`. |
| `--activities` | all five | One or more activity folder names (exact match). |
| `--max-frames` | `-1` (all) | Fit only the first *N* frames. Stage 0, the hip seed and the static root still read the whole clip. |

`--use-mamma` is still accepted, but it no longer works (§7.2).

For each selected session the script loads the calibration, then, for each activity folder in `resources/all_sessions/<sid>/`:

1. looks for `p0` and `p1` in `triangulation_results/<sid>/<activity>/` (a missing person is skipped),
2. creates `fit_results/<sid>_cfg<X>/<activity>/p<i>/` and copies the configuration into it as `config_used.yaml`,
3. fits both people **at the same time**, in two spawned processes on the same GPU, each logging to its own `fit_log.txt`.

If either fit fails, the script raises once both processes have finished and **stops**: the remaining activities and sessions are not processed. Existing results are overwritten; there is no skip-existing option.

`main.py` cannot be run on its own: it needs per-sequence arguments (person id, cameras, input folders) that only `fitter_pipeline.py` fills in.

### 3.2 Batch run — `../run_fitting.py`

Batch runs go through `run_fitting.py` in the parent `scripts/` folder. It runs on the host with a plain `python3`, and starts one short-lived docker container per job (`scripts/compose.yaml`), which sees only the job's GPU and runs `fitter_pipeline.py -c <config> --sid <sid> --activities <activities> [forwarded args]` in the `fitter` env, from this repository's root. A fresh container per job avoids a long-lived container losing its GPU: if CUDA is unavailable in a container (before the fit, or after a failed fit), the job is retried in a new one. Nothing is staged; the fit reads `resources/` directly. `../run_pipeline.py` chains extraction → triangulation → fitting and fits only the sessions whose triangulation succeeded.

```bash
# from scripts/
python3 run_fitting.py -c cfg_files/fit_smplx_final.yaml                   # auto-discover lego_task sessions, keep watching
python3 run_fitting.py -c cfg_files/fit_smplx_final.yaml 005013 004115     # only these sessions, then exit
python3 run_fitting.py -c cfg_files/fit_smplx_final.yaml --activities lego_task gaze_task --gpus 0,1 --per-gpu 4
python3 run_fitting.py -c cfg_files/fit_smplx_final.yaml 005013 --fitter-args --max-frames 500
python3 run_fitting.py -c cfg_files/fit_smplx_final.yaml 005013 --dry-run
```

| Flag | Default | Description |
|---|---|---|
| `sessions` (positional) | *auto-discover* | Explicit session ids, always run (even if already fitted). Without them, the script auto-discovers sessions (below) and keeps re-scanning for new ones. |
| `-c`, `--config` | *required* | Path relative to this repository (it must be under `scripts/`, the folder mounted in the containers). Forwarded to `fitter_pipeline.py`; also sets the `<X>` of the already-fitted check. |
| `--activities` | `lego_task` | Activities to fit, forwarded to `fitter_pipeline.py --activities`: **only `lego_task` by default**, unlike `fitter_pipeline.py` (all five). Also selects the audit files used by auto-discovery. |
| `--gpus` | all GPUs (or `$GPUS`) | Comma-separated whitelist of host GPU indices. |
| `--no-gpu-check` | off | Use the `--gpus` list as-is and never call `nvidia-smi` (useful when the probe stalls under load). Requires `--gpus`. |
| `--per-gpu` | `1` | Concurrent jobs (containers) per GPU. |
| `--skip-processed` | off | With explicit ids: skip those that already have `fit_results/<sid>_cfg<X>/` output (used by `run_pipeline.py`). |
| `--poll-interval` | `15` s | Interval between GPU and candidate re-checks. |
| `--dry-run` | off | Start the containers (checks the env and the GPU) but do not run the fit. |
| `--fitter-args ...` | — | Everything after this flag is forwarded to `fitter_pipeline.py`, e.g. `--max-frames 500` (give activities with `--activities`, not here). **Must be the last flag**: anything after it (including session ids) is forwarded too. |

**Auto-discovery.** Candidates come from the per-activity audit files `resources/<activity>_audit.csv` (`lego_task` → `lego_audit.csv`), written by `../utils/fill_status.py --activities <activity>`. A session is a candidate once its `triangulation_body`, `triangulation_face`, `triangulation_mano` and `fusion` columns all read `OK` in the file of at least one selected activity, and `fit_results/<sid>_cfg<X>/` is still empty or absent. Since `resources/` is only visible inside the containers, this check runs in a short CPU container, at most once a minute and only when a GPU slot is free. If an audit file is missing, the script exits and names it. `fill_status.py` writes the audit files under its own hard-coded data root (`RESOURCES_DIR = /data-fast/127-data1/npicello/3D_reconstruction`), so auto-discovery only works where that is the same folder as the `resources/` mounted in the containers.

A GPU is taken only if the host's `nvidia-smi --query-compute-apps` shows no process on it; after that, up to `--per-gpu` of the script's own jobs share it. The already-fitted check only looks for *any* output under `fit_results/<sid>_cfg<X>/`, not for every activity and person.

Ctrl-C stops the running containers and starts no new ones.

**Logs:** `scripts/run_logs/fitting_<run_id>/`: `<sid>.log` (output of each session's `fitter_pipeline.py`, all attempts appended; the per-person fit logs are the `fit_log.txt` files of §5.1), `<sid>.container.log`, and `summary.tsv` (`<sid>\t<exit_code>` per line).

### 3.3 Configuration

Settings are read from the YAML file passed with `-c` (`cmd_parser.py`, configargparse). `fitter_pipeline.py` passes only `-c` to the parser, so **every setting must be changed in the YAML file**. Per sequence, `fitter_pipeline.py` also sets `dataset` (`custom`), `data_folder`, `output_folder`, `gender` (`neutral`), `person_id`, `max_frames`, the cameras and the RTMO and SMPLer-X folders.

The file name must match `fit_smplx_<X>.yaml`: `<X>` names the output folder `<sid>_cfg<X>`, and `fitter_pipeline.py` fails on any other name. The shipped configuration is [`cfg_files/fit_smplx_final.yaml`](cfg_files/fit_smplx_final.yaml); new files in `cfg_files/` are git-ignored.

**Run and model keys** (values in `fit_smplx_final.yaml`):

| Key | Value | Description |
|---|---|---|
| `save_mesh` | `false` | Also write `meshes/<frame>_fit.obj`. Both visualization tools need it. (The parser default is `true`.) |
| `num_betas` | `16` | Shape coefficients (the 10 SMPLer-X betas are zero-padded). |
| `root_frame_count` | `150` | The static root is solved on frames 0–149 only, and the hip seed fills those frames (§4.5). |
| `joints_to_ign` | `[13, 14, 15, 16]` | Body rows left out of the Stage A data term (knees, ankles). |
| `joint_conf_threshold` | `0.1` | Keypoints at or below this confidence count as missing for gap-filling (§4.2). It has no other effect. |
| `hip_weight` | `1.0` | Multiplier on the hip rows in the Stage A data term. |
| `use_hands`, `use_face`, `use_face_contour` | `true` | Keep `true`: the row ranges in `main.py` assume the 127-row layout. |
| `use_pca`, `flat_hand_mean` | `false`, `true` | Full 45-D axis-angle hand poses; the zero pose is the flat hand. |
| `body_prior_type`, `num_gaussians` | `gmm`, `8` | GMM body-pose prior `priors/gmm_08.pkl`. |
| `left_hand_prior_type`, `right_hand_prior_type`, `jaw_prior_type` | `l2` | L2 priors of the hand and head stages. |
| `model_type` | `smplx` | Keep: the joint mapping exists only for SMPL-X. |
| `use_cuda`, `float_dtype` | `true`, `float32` | Run on the GPU (abort if CUDA is unavailable); floating-point precision. |
| `model_folder`, `prior_folder` | `models`, `priors` | Relative to the working directory. |

Parsed but with no effect on the fit: `gpu_id` and `max_persons` (use `CUDA_VISIBLE_DEVICES`; both people are always fitted), `num_pca_comps` (used only with `use_pca: true`), `use_vposer`, `expr_prior_type`, `shape_prior_type`, and `interpenetration` with its options. The collision term is not part of the windowed loss: `interpenetration: true` only builds the collision structure, which needs the compiled torch-mesh-isect.

**Tuning keys.** Most constants of the method have a key whose default, `null`, keeps the value set at the top of its module (`cvars.py`, `temporal_window/*.py`). Apart from `root_frame_count`, `fit_smplx_final.yaml` sets none of them. `cvars.configure()` and `temporal_window.configure()` apply the overrides once at start-up. Section 4 gives each stage's keys with their defaults. The constants without a key are changed in the code: the robustifier ranges of the root, hand and head stages, the 2D weight and per-joint 2D weights of the root solve, the hip-seed thresholds, the head-keypoint weights, the temporal weights of the hand and head stages, and the L-BFGS iteration counts.

---

## 4. Method

### 4.1 Overview

| Step | Module | Optimized | Held fixed | Evidence |
|---|---|---|---|---|
| Input preparation | `main.py` | — | — | gap-filling, keypoint weights |
| Stage 0 — shape | `temporal_window/betas.py` | `betas`, once | pose (zero) | bone lengths: upper arm, forearm, shoulder width |
| Static legs | `temporal_window/legs.py` | — | hips, knees, ankles, set from the GB camera | GB SMPLer-X |
| Static root | `temporal_window/root.py` | one `global_orient` + `transl` | shape, pose | 3D shoulders and seeded hips, multi-view 2D |
| Stage A — body | `temporal_window/body.py` | `body_pose` (except legs), `global_orient`, `transl`, per frame | shape, legs | 3D body keypoints |
| Stage B — hands | `temporal_window/hands.py` | hand poses, shoulders, elbows, wrists | root, rest of the body | 3D hand and arm keypoints, WiLoR pose |
| Stage B — head | `temporal_window/head.py` | neck, head, jaw, expression, eyes | root, rest of the body | 3D face landmarks, nose, eyes, ears |
| Stage C — smoothing | `temporal_window/smoothing.py` | every trajectory, closed form | — | — |

The design follows from the recording setup. The participants sit at a table for the whole session: knees and ankles are essentially never triangulated and hips rarely (in `005013/lego_task`, p0's hips are observed in 11–16 % of the frames and the knees and ankles in none), the shoulders genuinely lean over the table, and the hips barely move when they are visible. So the shape is fitted from bone lengths before any pose, the legs are held at the seated pose seen by the only camera that sees them, the pelvis is anchored to one static solve, and frames are coupled to their neighbours inside windows instead of being fitted one by one.

**Notation.** θ = `body_pose`, φ = `global_orient` (axis-angle), t = `transl`, β = `betas`, c = keypoint confidence. Every data term uses the Geman–McClure robustifier

$$\mathrm{GMoF}_\rho(r) = \frac{\rho^2 r^2}{r^2 + \rho^2},$$

applied to each coordinate of the residual in Stage A and in the 2D term of the static root, and to its Euclidean norm elsewhere. It is quadratic for |r| ≪ ρ and saturates at ρ² for outliers. Several stages **anneal** ρ geometrically from a coarse to a fine value over their L-BFGS steps: a fixed fine ρ gives almost no gradient to a target that starts far away, while a coarse ρ lets real outliers pull the fit. D₁(x) and D₂(x) are the squared norms of the first and second differences of x, averaged over the frames of a window, and R₆ is the 6D rotation representation (first two columns of the rotation matrix).

### 4.2 Input preparation

1. **Frames.** N is the number of frames in `body.npy`, limited by `--max-frames` and by the length of `smpl.npy`.
2. **Gap-filling** (Stages A and B; Stage 0, the hip seed and the static root read the keypoints without it). For each keypoint, a run of at most 3 missing frames (`kp_fill_max_gap`) between two observed frames is filled by linear interpolation, with confidence 0.3 (`kp_fill_conf`). A keypoint counts as missing if its confidence is ≤ `joint_conf_threshold`. Longer gaps are left to the priors and the temporal terms. This removes the observed/unobserved flicker that would otherwise tug a limb every time a detection reappears.
3. **Weights.** Stage A uses the body rows only, with weight w = c² (`kp_conf_power` = 2) for an observed keypoint. The loss squares the weight, so low-confidence detections are suppressed as c⁴. Knees and ankles are excluded (`joints_to_ign`) and the hips multiplied by `hip_weight`. The hand and head stages use w = c.
4. **Initialization.** `smpl.npy` gives β (zero-padded to `num_betas`) and the per-frame θ, φ, t. The leg values of θ are replaced by the static leg pose (§4.4), and φ, t by the static root (§4.5). The hand poses start from the WiLoR `hand_pose` of the hand files (§4.7); jaw, expression and eyes start from zero (§4.8).

### 4.3 Stage 0 — shape from bone lengths

SMPLer-X's shape is a good start, but its limb lengths can be off by several centimetres, which no pose can compensate. Bone lengths do not depend on the pose, so β is fitted to them once, before any pose fitting, and then shared by all frames.

- **Targets.** For each segment group (upper arm: shoulder–elbow, forearm: elbow–wrist, shoulder width), the target is the confidence-weighted median length over all frames of the clip where both end points have confidence > 0.1 (`betas_conf_thr`); each sample is weighted by the lower of its two end-point confidences. Left and right are pooled into one target, because SMPL-X's shape space is left–right symmetric. A shoulder–hip "trunk" group is written but commented out in `BETAS_SEGMENTS`: hips are rarely triangulated in these sessions, and the few confident samples give a target that is biased short.
- **Group weight** w_g = min(1, n / 50) for n valid samples (`betas_nsat`): it depends on the number of samples, not on the fraction of frames.
- **Loss.** With ℓ_g(β) the model's segment length at zero pose (mean of the left and right sides), ℓ̂_g the target and β₀ the SMPLer-X shape:

$$L(\beta) = 1000 \sum_g w_g\, \mathrm{GMoF}_\rho\big(\ell_g(\beta) - \hat\ell_g\big) + 0.05\,\lVert P(\beta-\beta_0)\rVert^2 + 5\,\lVert (I-P)(\beta-\beta_0)\rVert^2$$

  P projects onto the few directions of β that the bone lengths constrain (the span of their gradients at β₀, from a QR decomposition). The shape moves freely along them, while the other directions (girth: belly, neck), which no target constrains, stay at SMPLer-X's values. Keys: `betas_len_w` = 1000, `betas_anchor_w` = 0.05, `betas_null_w` = 5.
- **Optimization.** 3 L-BFGS steps (`betas_steps`), ρ annealed from 0.15 m to 0.03 m (`betas_rho0`, `betas_rho1`). A group still more than 2 × `betas_rho1` = 6 cm from its target at the end is reported as `[saturated …]`: the fit treated it as an outlier. If no segment is observed, or the result is not finite, the SMPLer-X shape is kept.

### 4.4 Static legs

The leg values of θ (hips, knees and ankles: 18 values) are not fitted. Only the GB (back) camera sees the legs, and its own SMPLer-X estimate articulates them well and stays almost constant over a clip. So the legs are set to the per-value median of GB's `body_pose` over the frames where the person is detected (`GB_smplx.npy`; camera set by `leg_pose_cam`).

SMPLer-X's hip angles are relative to its own pelvis estimate, which splits the seated ambiguity between pelvis pitch and hip flexion differently from the solved root. Once the static root is solved (§4.5), the hip rotations H are re-expressed under it so that the thighs keep the world direction GB saw: H′ = D·H, with D = R(φ_static)ᵀ · R_GBᵀ · R(φ_GB), where R_GB is the GB extrinsic rotation and φ_GB the median SMPLer-X root (GB camera frame). Knees and ankles are relative to the thigh and stay as they are.

Without `GB_smplx.npy` (or without this person in it), only the flexion (x rotation) of the hips and knees is set, to a fixed template of −1.1 rad and 1.3 rad (`seated_hip_x`, `seated_knee_x`); the other 14 leg values keep the per-frame values of `smpl.npy`. In both cases the legs get zero gradient in Stage A (`freeze_legs: true`), are not optimized by the later stages, and get the strongest smoothing in Stage C. The two foot joints are not part of the leg values: no keypoint depends on them, so only the pose prior, the stillness anchor and the temporal terms of Stage A act on them.

### 4.5 Static root

With the hips hidden, a per-frame root would be placed by the shoulders, which lean over the table. Root position and spine bend then cannot be told apart frame by frame, and the root drifts or jitters. When the hips are visible, they barely move. So one root (φ_static, t_static) is solved for the whole sequence, and Stage A keeps every frame close to it.

**Hip seed** (`lift_hip_seed()`). Hips are almost never triangulated, but most frames have a confident 2D hip detection in at least one camera, and the ray through that detection passes within a few millimetres of the true hip: only the depth along the ray is unknown. The seed needs the calibration and RTMO.

1. A camera is used only if, over the whole clip, the projected triangulated shoulders lie within 15 px (median) of its own RTMO shoulders (score ≥ 0.3). GB failed this check in all seven sessions checked during development.
2. In each frame of the solve window (below) with both triangulated shoulders observed, each confident 2D hip (score ≥ 0.3) is back-projected as a ray, and its depth is solved so that the hip lies at the measured distance from both shoulders, same side and opposite side (Gauss–Newton from the far ray–sphere intersection; the two distances also resolve the near/far ambiguity). The distances are the confidence-weighted median over the clip when at least 20 frames have both shoulders and the hip observed, otherwise the rest-pose distances of the fitted shape.
3. The per-frame points (camera with the highest hip score in each frame) are pooled into one component-wise median 3D point per side, written with confidence 0.5 into every window frame whose own hip confidence is lower.

The seed only feeds the static root solve; Stage A does not see it.

**Solve** (`solve_static_root()`).

- **Frames.** The pool is frames `root_frame_start` … `root_frame_start + root_frame_count − 1` (the whole clip if `root_frame_count` is unset; 0–149 in the shipped configuration). Every k-th frame of the pool is used, with k = min(30, ⌊pool size / 32⌋), at least 1 (`root_stride`; k = 4, i.e. 38 frames, in the shipped configuration), keeping the frames with at least one observed shoulder or hip. Each frame uses its initial θ with the static legs.
- **Rigid reduction.** With θ fixed, changing (φ, t) only moves the posed skeleton rigidly about the rest-pose pelvis p₀: x = R(φ)(x₀ − p₀) + p₀ + t. The zero-root joints x₀ are computed once, so the optimization never runs the body model.
- **Loss.**

| Term | Loss | Key = default |
|---|---|---|
| 3D trunk | w_D² · mean over frames of Σ w² GMoF_ρ(‖x̂ − x‖), over shoulders and hips, w = c² | `root_data_w` = 100; ρ: 0.20 → 0.05 m (code) |
| 2D | w_2D² · (1/n) Σ over cameras, frames and joints of (c · m_j)² · Σ_uv GMoF_ρ(û − u) / f² | w_2D = 100 (code); ρ: 200 → 50 px (code); detections with score < `root_conf_floor` = 0.3 ignored |
| Anchor | λ_φ ‖R₆(φ) − R₆(φ₀)‖² + λ_t ‖t − t₀‖², toward the median initial root (φ₀, t₀) of the selected frames | `root_go_anchor_w` = 3, `root_tr_anchor_w` = 3 |

  f is the camera's focal length and n the number of frames. The 2D term uses every camera that has an RTMO file, including those left out of the hip seed. Its joint weights m_j let the hips (2.0) set the pelvis position and the knees and ankles (1.0), which hang from the frozen legs, set its pitch; the shoulders weigh 1.0, the nose, eyes and ears 0.1, the elbows and wrists 0.05.
- **Optimization.** 3 L-BFGS steps (`root_steps`), both ρ annealed. When the GB leg pose and calibration are available, the legs are then re-aligned to the solved root (§4.4), the root is solved once more with the corrected legs, and the legs are re-aligned again.

**Free or frozen root.** By default (`freeze_root: false`), the static root is the starting point of every frame and the target of the root anchor in Stage A, which lets the pelvis follow the data by a few centimetres. With `freeze_root: true` it is used as-is for every frame; after Stage A the root is then solved once more on the fitted pose, and Stage A is re-run if the root moved by more than 5 mm or 0.5° (`root_refit`, `root_refit_thr_mm`, `root_refit_thr_deg`). With `solve_static_root: false` the per-frame SMPLer-X root is used instead.

### 4.6 Stage A — windowed body fit

Stage A fits θ, φ and t of all frames. Instead of solving frame by frame, it optimizes **windows of 32 consecutive frames jointly**, in one batched SMPL-X forward pass, with velocity and acceleration terms coupling each frame to its neighbours on both sides. Unlike a per-frame fit pulled toward the already-fitted previous frame, a poorly observed frame is interpolated from the frames around it.

**Windows.** W = 32 frames (`win_size`), overlapping by O = 8 (`win_overlap`), so windows start at frames 0, 24, 48, … The first window commits all its frames; each later window re-solves its first 8 frames, pinned by the boundary term to the values already committed, and commits the others (24, or fewer in the last window). The last window is padded to 32 frames by repeating its last frame with zero data weight; padded frames are not committed. The hand and head stages use the same windows.

**Variables.** θ (63 values per frame; the 18 leg values are held fixed) and, with `freeze_root: false`, φ and t (3 + 3 per frame). β is shared and fixed.

**Loss.** Body rows 0–16 only; hands and face are fitted in Stage B.

| Term | Loss | Key = default |
|---|---|---|
| 3D data | s_d² · mean over frames of Σ_j w_j² Σ_xyz GMoF_ρ(x̂ − x) (per coordinate) | `stage_data_weights` = [100, 150, 200]; `data_rho` = 0.25 m |
| Pose prior | λ · mean GMM negative log-likelihood of θ (best of 8 components) | `lambda_pose` = 0.5 |
| Angle prior | λ · exponential barrier against elbow and knee hyper-extension | `lambda_angle` = 0.3 |
| Cervical sharing | λ · mean ‖θ_head − θ_neck‖²: neck and head bend together, without a kink or opposite twists | `lambda_cerv` = 0.1 |
| Velocity | s_t · (λ_θ D₁(θ) + λ_t D₁(t) + λ_φ D₁(R₆(φ))) | `lambda_vel_bp` / `_tr` / `_go` = 20 / 60 / 60; `stage_temporal_weights` = [2.0, 1.0, 0.5] |
| Acceleration | s_t · (λ_θ D₂(θ) + λ_t D₂(t) + λ_φ D₂(R₆(φ))) | `lambda_acc_bp` / `_tr` / `_go` = 70 / 120 / 350 |
| Root anchor | λ · (mean ‖φ − φ_static‖² + mean ‖t − t_static‖²) | `lambda_root` = 2000 |
| Orientation consensus | λ · mean of g · ‖R₆(φ) − R̄₆‖² (below) | `lambda_go_anchor` = 20 |
| Stillness | λ · mean of Σ_d m_d (θ_d − θ̄_d)² (below) | `lambda_bp_still` = 15 |
| Window boundary | λ · Σ over the 8 overlap frames of ‖θ − θ′‖² + ‖φ − φ′‖² + ‖t − t′‖² (′ = committed value) | `lambda_bnd` = 1000 |

- **Schedule.** Each window is solved in 3 sub-stages of 10 L-BFGS steps each (`stage_lbfgs_steps`): s_d and s_t move from smooth and regularized to data-driven. Acceleration is weighted more than velocity so that fast but smooth motion is not damped, only jitter.
- **Orientation consensus.** The gate g = max(0, 1 − n / n_win), with n the number of observed body keypoints in the frame and n_win the number observed anywhere in the window, is 0 for a fully observed frame and grows as keypoints drop out. The target R̄₆ is the window's mean orientation weighted by n, with no gradient through it, so poorly observed frames are pulled toward the well-observed ones and never the reverse.
- **Stillness.** Pulls θ toward the window's current mean pose, with no gradient through the mean. It removes the small steady wobble that the acceleration term, which only penalizes change, lets through. The neck and head are excluded (m_d = 0), since their own 3D data places them. With `freeze_root: true` the spine is excluded too, because it then carries all trunk motion; with a free root, pinning the spine is what keeps root and spine from explaining the same shoulder motion twice.
- **Rotations.** The velocity and acceleration of φ are measured on R₆(φ), so the 2π wrap of axis-angle at |φ| = π does not distort them. The anchor and boundary terms use φ unwrapped to the 2π-equivalent vector nearest the previous frame.

For every window the log prints the mean 3D error of the observed keypoints on the committed frames (`[win f…] committed … resid=… mm`); at the end it prints the mean over all frames and the jerk of the output.

### 4.7 Stage B — hands

Root and body stay at their Stage A values, except the shoulder, elbow and wrist values of θ (18), which are refined together with the two hand poses (45 values each), so that the arm can bring the hand onto its keypoints.

| Term | Loss | Key = default |
|---|---|---|
| 3D data | w_D² · mean over frames of Σ_j w_j² GMoF_ρ(‖x̂ − x‖), over the 42 hand keypoints and the elbows and wrists (w = 2c for these, so that 4 arm points are not outvoted by 40 finger points) | `hand_data_w` = 50; ρ: 0.15 → 0.05 m (code) |
| WiLoR anchor | w² · Σ over hands of mean ‖h − h_WiLoR‖² | `hand_wilor_w` = 0.8 |
| Hand prior | w² · Σ over hands and frames of ‖h‖² | `hand_prior_w` = 0.1 |
| Arm anchor | λ · mean ‖θ_arm − θ_arm(Stage A)‖² | `hand_arm_anchor` = 0.5 |
| Temporal | 5 Σ D₁ + 15 Σ D₂, over both hands and θ_arm | code |
| Window boundary | as in Stage A, on the hands and θ_arm | `lambda_bnd` = 1000 |

The hand poses start from the per-frame WiLoR MANO pose stored in the hand files (fused across views by `mano_triangulation.py`), which is also the anchor target; frames without one start from, and are pulled toward, the flat hand. Each window runs 15 L-BFGS steps (`hand_steps`) with ρ annealed. The stage is skipped if there are no hand, elbow or wrist keypoints and no WiLoR poses (or with `use_hands: false`). An arm-only placement phase before the joint solve exists but is disabled (`hand_place_steps: 0`).

### 4.8 Stage B — head

Root and body stay fixed, except the neck and head values of θ (6), which are refined together with the jaw pose, the 10 expression coefficients and the two eye poses.

The 51 inner face landmarks (rows 76–126) are compared with points on the mesh surface, interpolated with the landmark embedding of the SMPL-X model file (`lmk_faces_idx`, `lmk_bary_coords`), so they follow jaw and expression; the face contour is not used. These landmarks lie roughly on one plane and leave the rotation of the skull about it loose; the nose, eyes and ears fix it. Triangulated ears can be biased by several centimetres, so they get a lower weight and a fixed, tight robustifier: a biased ear saturates as an outlier instead of rotating the skull.

| Term | Loss | Key = default |
|---|---|---|
| Face landmarks | w² · mean over frames of Σ c² GMoF_ρ(‖x̂ − x‖), 51 landmarks | `head_face_w` = 60; ρ: 0.20 → 0.05 m (code) |
| Head keypoints | mean over frames of Σ_j c² k_j² GMoF_ρj(‖x̂ − x‖), nose, eyes and ears | k = 10 (nose, eyes), 2 (ears) (code); ρ annealed as above for nose and eyes, `head_ear_rho` = 0.02 m fixed for the ears |
| Neutral head | w² · mean ‖θ_neck,head‖² | `head_pose_w` = 0.1 |
| Cervical sharing | λ · mean ‖θ_head − θ_neck‖² | `lambda_cerv` = 0.1 |
| Stage A anchor | λ · mean ‖θ_neck,head − θ_neck,head(Stage A)‖² | `head_anchor` = 0.1 |
| Jaw prior | w² · Σ over frames of ‖jaw‖² | `head_jaw_w` = 1 |
| Expression prior | w² · mean ‖expression‖² | `head_expr_w` = 1 |
| Eye prior | w² · (mean ‖left eye‖² + mean ‖right eye‖²) | `head_eye_w` = 1 |
| Temporal | 5 Σ D₁ + 15 Σ D₂, over neck/head, jaw, expression and eyes | code |
| Window boundary | as in Stage A, on all head variables | `lambda_bnd` = 1000 |

Neck and head start from Stage A; jaw, expression and eyes start from zero. Each window runs 25 L-BFGS steps (`head_steps`) with ρ annealed. The stage is skipped if there are no face landmarks and no nose, eye or ear keypoints (or with `use_face: false`). For the first window, the log prints the landmark error before and after the stage (`[head-init]`, `[head-final]`).

### 4.9 Stage C — whole-sequence smoothing

After the windowed stages, every trajectory is smoothed once more over the whole sequence, without windows and therefore without seams. Each channel (one parameter over time) of the fitted trajectory y is replaced by the Whittaker–Eilers smoother

$$x^\star = \arg\min_x \sum_t (x_t - y_t)^2 + \lambda \sum_t (x_{t+1} - 2x_t + x_{t-1})^2,$$

i.e. the banded linear system (I + λ D₂ᵀD₂) x = y, solved directly with `scipy.linalg.solveh_banded`. It has no phase lag, and since the mesh is a function of the parameters, smoothing the parameters smooths the mesh. Larger λ is smoother: the perceived cut-off scales roughly as λ^(−1/4) of the Nyquist frequency. λ = 0 disables a group.

| Trajectory | λ (key = default) |
|---|---|
| `body_pose` | `smooth_lam_bp` = 50 |
| leg values of `body_pose` | `smooth_lam_leg` = 1000 |
| `global_orient` (unwrapped) | `smooth_lam_go` = 200 |
| `transl` | `smooth_lam_tr` = 200 |
| hand poses | `smooth_lam_hand` = 20 |
| jaw, expression, eyes | `smooth_lam_head` = 20 |

### 4.10 Optimization details

- **Optimizer.** PyTorch L-BFGS with strong-Wolfe line search and learning rate 1, created anew for every solve: once in Stage 0, per solve in the static root, per window and sub-stage in Stage A, and per window in the hand and head stages. One step runs at most 10 iterations in Stage A and in the head stage, 12 in the hand stage, and 20 in Stage 0 and the static root.
- **Keep-best** (static root, Stage A, hand and head stages). The parameters are saved before every step. A non-finite loss ends the stage; at the end, the final state is kept only if it is finite and no worse than the best state seen, otherwise the best state is restored. Stage 0 only falls back to the SMPLer-X shape if its result is not finite.
- **Loss caps** (static root and windowed stages). Each loss term above 10⁵ is scaled down to 10⁵, keeping its gradient direction, so that a spike stays finite and the line search can reject the step.
- **Gradient clipping** at norm 10 in the windowed stages.
- **Models.** Two SMPL-X instances: one created with batch size 1, used by Stage 0, the hip seed, the diagnostics and the output (the last two pass all parameters explicitly, in chunks of 512 frames), and one with batch size `win_size` = 32, used by the static root and the windowed stages.
- **Determinism.** Seeds are fixed (42) and deterministic algorithms are requested with `warn_only`. Some CUDA operations used here have no deterministic implementation (e.g. `median` with indices, `cumsum`, and the backward pass of the `index_select` in `JointMapper`); PyTorch only warns about them, so results can differ slightly from run to run.

---

## 5. Outputs

### 5.1 Files

```text
resources/fit_results/<sid>_cfg<X>/<activity>/
├── p0/
│   ├── body_smplx.json        # SMPL-X parameters: one JSON object per line, one line per frame
│   ├── meshes/                # <frame:06d>_fit.obj, only with save_mesh: true (the folder is always created)
│   ├── config_used.yaml       # copy of the configuration
│   ├── fit_log.txt            # full log of this person's fit
│   ├── timing.json            # Stage A wall time and per-frame mesh-export time
│   └── failed_frames.txt      # only if some frames could not be written
├── p1/
│   └── …
└── <camera>_fit_render.mp4    # written by visualization/vis_fit_on_video.py
```

`<X>` comes from the configuration file name: `fit_smplx_final.yaml` writes to `<sid>_cfgfinal`.

### 5.2 `body_smplx.json`

Each line is one frame:

| Key | Shape | Description |
|---|---|---|
| `frame_idx` | int | Frame index in the source video (0-based). |
| `betas` | (16,) | Shape (`num_betas`), identical in every frame. |
| `global_orient` | (3,) | Root rotation, axis-angle, world frame. Unwrapped so that consecutive frames are continuous. |
| `transl` | (3,) | SMPL-X translation, metres, world frame: the pelvis lies at its rest-pose position (which depends on `betas`) plus `transl`. |
| `body_pose` | (63,) | 21 body joints × axis-angle, relative to the parent joint. |
| `left_hand_pose`, `right_hand_pose` | (45,) each | 15 finger joints × axis-angle; zero is the flat hand (`flat_hand_mean`). |
| `jaw_pose`, `leye_pose`, `reye_pose` | (3,) each | Axis-angle. |
| `expression` | (10,) | Expression coefficients. |

To get the mesh, re-create the model with the settings of the fit (neutral, no hand PCA, flat hand mean). From the repository root:

```python
import json, torch, smplx

rows = [json.loads(l) for l in open('../../resources/fit_results/005013_cfgfinal/lego_task/p0/body_smplx.json')]
model = smplx.create('models', model_type='smplx', gender='neutral',
                     num_betas=len(rows[0]['betas']), use_pca=False, flat_hand_mean=True)
frame = rows[0]
out = model(**{k: torch.tensor([v], dtype=torch.float32) for k, v in frame.items() if k != 'frame_idx'})
vertices = out.vertices[0]        # (10475, 3), metres, world frame; same as meshes/<frame>_fit.obj
```

### 5.3 Reading the log

`fit_log.txt` reports, stage by stage, the quantities worth checking:

| Line | What it tells |
|---|---|
| `[kp gapfill] interpolated N keypoint-frame(s)` | How much gap-filling was needed. |
| `[static legs] GB median over N frames hipX … kneeX …` | Source and angles of the leg pose; `keeping the SEATED_LEGS template` means the fixed template was used. |
| `[stage0 betas] <group> tgt=… (n=…) model A → B cm` | Bone-length target, and model length before → after. `[saturated …]`: the target stayed more than 6 cm away and was treated as an outlier. |
| `[hip seed] … good_cams=[…] window=[a,b)` | Cameras used for the hip seed. |
| `[static root] per-joint 3D resid (median mm)` and `fit N frames … trunk resid p50/p95 … Δinit-median …` | Fit of the static root on the shoulders and hips, and how far it moved from the initial root. |
| `[static legs] hips re-aligned … (pelvis delta X°)` | Rotation between GB's pelvis and the solved root. |
| `[win fNNNNN] committed n resid=… mm` | Mean 3D error of the observed body keypoints, per window. |
| `[stageA] mean committed residual`, `output accel` | Stage A summary. A steady error with lower jerk means jitter was removed, not motion damped. |
| `[arm-resid] after …`, `[R-arm bones]` | Elbow and wrist errors (mm) after Stage A, the hand stage and Stage C; model vs triangulated right-arm bone lengths. |
| `[head-init]`, `[head-final] lmk dist mean/max` | Face-landmark error before and after the head stage (first window). |
| `[stageC smooth] <trajectory> λ=… accel A → B` | Effect of the final smoothing on `body_pose`, `global_orient` and `transl`. |
| `[timing] …` | Wall time per stage. |

Every `log_every` (50) loss evaluations, the optimizations also print their loss terms (`[win …]`, `[hand …]`, `[head …]`, `[root]`).

---

## 6. Visualization

The two visualization tools read the per-frame meshes, so the fit must run with **`save_mesh: true`** (the shipped configuration has `false`).

- **`visualization/vis_fit_results_viser.py`** — interactive 3D viewer (viser) at http://localhost:8080: both people's meshes over the triangulated keypoints they were fitted to (body red, left hand green, right hand blue, face yellow), with a frame slider and playback.
  ```bash
  python visualization/vis_fit_results_viser.py --sid 005013 --activity lego_task --cfg final
  ```
  Other options: `--max-frames`, `--fps`, `--autoplay`, `--mesh-opacity`, `--point-size`, `--up`, and `--fit-root` / `--gt-root` for other results and triangulation folders. All meshes are loaded before the viewer starts; `--max-frames` only shortens the playback. If you use `--scene-dir` with a `<sid>_cfg<X>` folder, also pass `--cfg ""`: otherwise a second `_cfg<X>` suffix is appended (the default `--cfg` is `m1`).
- **`visualization/vis_fit_on_video.py`** — draws the fitted meshes, the projected triangulated keypoints and the RTMO hip detections over the GF and GB videos (`resources/all_sessions/<sid>/<activity>/<camera>.mp4`), and writes `<camera>_fit_render.mp4` next to `p0/` and `p1/`. Hip detections below 0.3, which the root solve ignores, are labelled `drop`.
  ```bash
  python visualization/vis_fit_on_video.py --sid 005013 --activities lego_task --cfg final --max-frames 600
  ```
  `--cfg` is the `<X>` of the results folder; its default, empty, looks for `fit_results/<sid>/`, which `fitter_pipeline.py` never writes, so always pass it. `--sid` takes one or more substrings (default: every session), and `--activities` defaults to all five.
- **`visualization/vis_joint_mapping.py`** — prints the joint-index tables of the upstream ADT skeleton format (not the layout of §2.2); with `--model-folder models/` it also plots them in 3D and saves `joint_mapping.png`.

---

## 7. Limitations and known issues

### 7.1 Limitations

- **Seated setting by design.** The legs are never fitted, and the pelvis is held near one static root by a soft anchor that is stiff beyond about 5 cm. Standing up, walking or moving the chair cannot be represented. With the shipped configuration the static root comes from the first 150 frames, so a participant who moves later is still pulled toward the initial position.
- **Partial shape.** Only arm and shoulder lengths constrain β; trunk length and girth stay at the SMPLer-X estimate. Neutral model only.
- **3D data only after the root.** Stages A and B fit the triangulated 3D points; multi-view 2D detections are used only by the hip seed and the static root. Triangulation errors (e.g. biased ears) reach the fit, damped by the robustifier and the weights.
- **RTMO frame index.** The RTMO arrays are indexed by position, not by their `fidx` (as in the triangulation stage). A frame that RTMO skipped (an unreadable JPEG in image mode) shifts the 2D detections of every later frame by one.
- **Hands.** Frames without a WiLoR pose start from, and are pulled toward, the flat hand.
- **Face.** No contour landmarks and 10 expression coefficients; the eyes have no data and stay near neutral.
- **No contact or collision terms.** Nothing prevents hands from going through the table or body parts from intersecting.
- **No identity handling.** `p0`/`p1` are used as numbered by the triangulation stage.
- **No resume.** Re-running overwrites, and a failed person stops `fitter_pipeline.py` (§3.1).

### 7.2 Known issues (November 2026)

- **`--use-mamma` is broken.** `fitter_pipeline.py` still accepts the flag, left from an optional mamma reference that is no longer part of the pipeline, but `mamma_loader.py` has been removed. With the flag, every sequence that has a `resources/mamma_results/<sid>/<activity>/` folder fails with `ModuleNotFoundError: No module named 'mamma_loader'`, which stops the run.
- **`term_cap` has no effect.** `_cap()` binds its default cap when it is defined (`temporal_window/_common.py:117`), and every call uses that default, so 10⁵ is always used.
- **Face rows of `JointMapper`.** SMPL-X lists the 17 contour landmarks after the 51 inner ones, the data before them, so mapped rows 59–126 do not correspond to data rows 59–126. The fit does not use these rows; only the head stage's fallback for a model file without a landmark embedding would, and the official `SMPLX_NEUTRAL.npz` has one.
- **Prior types.** `none` does not work for any prior: `main.py` moves every prior to the device and fails with `AttributeError`. `gmm` for the hand priors looks for `priors/gmm_45.pkl` (`num_pca_comps` Gaussians), which does not exist.
- **Help texts in `cmd_parser.py`.** `joint_conf_threshold` says that keypoints below it are dropped, but it only gates gap-filling (§4.2). `root_frame_count` says that the stride drops to 1 for a short pool, but it is ⌊pool / 32⌋ (4 for the shipped 150 frames).

---

## 8. Citation

This stage builds on SMPLify-X and the SMPL-X body model; the GMM body-pose prior and the angle prior come from SMPLify:

```bibtex
@inproceedings{pavlakos2019smplx,
  title     = {Expressive Body Capture: {3D} Hands, Face, and Body from a Single Image},
  author    = {Pavlakos, Georgios and Choutas, Vasileios and Ghorbani, Nima and Bolkart, Timo and Osman, Ahmed A. A. and Tzionas, Dimitrios and Black, Michael J.},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2019}
}

@inproceedings{bogo2016smplify,
  title     = {Keep it {SMPL}: Automatic Estimation of {3D} Human Pose and Shape from a Single Image},
  author    = {Bogo, Federica and Kanazawa, Angjoo and Lassner, Christoph and Gehler, Peter and Romero, Javier and Black, Michael J.},
  booktitle = {Computer Vision -- ECCV 2016},
  series    = {Lecture Notes in Computer Science},
  publisher = {Springer},
  year      = {2016}
}
```
