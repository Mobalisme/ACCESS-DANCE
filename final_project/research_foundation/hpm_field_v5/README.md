# HPM Field V5

V5 reads the completed V4 follow-up under `hpm_field_v4/runs/followup_20261203_221528_644`. It writes a new directory under `hpm_field_v5/runs`. The V4 baselines and the protected final test are outside the write path.

## Run in the local GPU environment

```powershell
& 'C:\Users\smsmv\ACCESS-DANCE\final_project\research_foundation\hpm_field_v5\run_v5.ps1'
```

The script explicitly uses `ai_ml_final/python.exe`, adds its DLL directory for this process, and defaults to CUDA. Use `-Epochs 1 -Seeds 416 -SkipDemo` for a shorter run. The default experiment uses two seeds, two recording-family folds and up to 64 fits of 12 epochs. It performs CPU decoding and optical flow and GPU action training. The only completed V5 run from Work is the independent JavaScript synthetic check. Read the summaries in the new run before interpreting model performance.

## V4 evidence and file audit

The provided terminal summaries report 9.429, 9.573, 9.578 and 10.411 crop px for Uniform, Source Prior, Joint Agreement and Combined. The differences from Uniform are +0.144, +0.149 and +0.982 px on the original `wave_2` development split. They prioritize keeping uniform loss as a development baseline.

The supplied timeline totals at 2, 5, 10 and 15Hz are 672, 1,679, 3,356 and 5,034 unique frames. Candidate counts are 268, 931, 1,299 and 1,624. The original 674 V4 pose frames are a different archive with its own sample schedule. A higher candidate count can arise from greater temporal resolution or fragmented rule detections.

`v4_followup_audit.json` records the actual file inventory, opens the eight follow-up checkpoints, compares the sampling report with the NPZ timelines and surfaces the original per-recording/per-joint acceptance and video decode audit. A saved `Issues: 0` means the earlier auditor found no reported mismatch across selected-trial references, checkpoint presence/size, saved joint CSV/NPZ coordinates and statuses, candidate CSV/JSON and video decoding/coverage. It does not cover validity of pseudo targets, correctness of every checkpoint tensor or action accuracy. The V5 add-on loads weight dictionaries to check that they are nonempty.

## MediaPipe ROI calculation

In the evaluated MediaPipe calculator source, the warning is emitted when a normalized rectangle is supplied without image dimensions. The fallback rotates normalized coordinates around the center before scaling and translating them. The pose detection ROI graph expands both axes by 1.25 and enables `square_long`. V4 supplied square 128×128 images and static landmark detection. These observations make the warning compatible with the intended geometry. They do not prove the contents of the installed graph or match to anatomical ground truth.

The V5 `roi_check.json` compares predictions for an RGB crop and its mirrored crop after restoring coordinates and swapping anatomical left/right. It also measures the external source-to-crop round trip. This checks symmetry consistency and the affine independently. Human landmark accuracy and MediaPipe's internal projection remain separate.

- https://chromium.googlesource.com/chromium/src/+/08cc57e2c33680b0e240d23d6f286f100421ab0e/third_party/mediapipe/src/mediapipe/calculators/util/landmark_projection_calculator.cc
- https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/pose_landmark/pose_detection_to_roi.pbtxt

## Dynamic Field pilot

OpenCV's pyramidal Lucas–Kanade rejects points that cannot return near the start of a forward–backward cycle. In TAPIR's public implementation, query features and feature pyramids repeatedly refine trajectory, occlusion and expected-distance outputs through `refine_pips`. V5 shares the idea of maintaining evidence about track reliability and uses simple local flow as a reproducible starting point.

For adjacent particle groups, fit two maps `y = R_i x + t_i` using cycle reliability and iteratively downweighting large residuals. At their shared center `p`, the projected motion agrees. Therefore `(R_0 - R_1) p = t_1 - t_0`. This removes translations common to both groups. If the fitted rotations are nearly equal or fit residuals are high, a motion-only pivot is withheld. Actual arm motion in 3D can violate planar rigidity. Real-video memberships in this pilot use the previous MediaPipe upper-arm and forearm regions. The method still needs those regions as input.

`node synthetic_pivot.mjs` reproduces the independent synthetic check in `results/synthetic_pivot.json`. Each of three seeds ran 300 known cases per type. The full-coverage clean average was 0.60 px. With 25% noisy point correspondences, unweighted fits had 85.9% coverage and 7.07 px mean error on accepted cases. Residual downweighting had 99.2% coverage and 2.14 px mean error on accepted cases. No pivots were returned for 900 low-relative-rotation cases. Accepted-case averages have different coverage and are not paired comparisons. The GPU script also runs the Python operator with a separate synthetic generator before real clips.

Real output `real_elbow_pivots.csv` contains frame pairs and candidate rejection or coordinates. `real_elbow_pivot_summary.json` compares with carrying the previous joint forward on the same accepted cases and reports coverage. Its reference is the next MediaPipe estimate.

- https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html
- https://github.com/google-deepmind/tapnet/blob/main/tapnet/torch/tapir_model.py

## Action experiments

All rates use the same overlapping two-second windows on the same PTS timeline. One fold holds out both Ballet clips together and the other holds out Chelsie. The normalized features and model are fitted on the other recording family. The shared reference is a frozen 15Hz candidate timeline. The nine focus labels are multilabel outputs, and missing candidates serve as negatives only for this proxy. There are currently no verified behavior labels in this experiment. Independent tests are excluded from screening.

Spatial features are pooled RGB and image edges. Dynamic features pool optical flow speed/direction, valid-track rate and forward–backward confidence. Structural features use shoulder-normalized joint positions and velocities, elbow angles and visibility masks. The same GRU training budget is used for the four sampling rates with Structural, Dynamic, and their combination. All seven stream combinations are screened at 15Hz. Macro F1 measures agreement with 15Hz rules. Per-label output identifies where a training fold lacks positives or negatives. `coverage.json` includes merged candidate intervals, overlapping windows, clip and family counts. The existing 30-label catalog is read for inventory where its JSON schema can be recognized. The V5 nine-label proxy leaves the original catalog in place.

`screening.json` compares the two seeds per development family to a 15Hz structural baseline. A setting is shortlisted only if the mean does not decline in either family and the improvement averaged across families reaches 0.02 macro F1. This screen cannot establish independent generalization. Model predictions shown in the demo are from a family held out of training, using a preselected setting and noncausal two-second windows.

The public COCO keypoint task could support a static joint check with human annotations once appropriate sitting and occlusion subsets and image permissions are established. It does not by itself supply the temporal elbow pivot benchmark. No public images were imported into either training or model selection.
