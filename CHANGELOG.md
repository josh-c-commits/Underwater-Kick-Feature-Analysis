# Change history

## Unreleased

Changes since `15d74a5` (14 December 2026). The [quickstart](README.md#quickstart)
uses the existing `stable` extractor. The new commands help review a run,
collect labels and compare experimental settings. The [measurement decisions](docs/measurement-decisions.md)
still govern hip speed, kick events, coverage and the cadence-only fallback.

### Running and reviewing a swim

- **Conversion progress.** Interactive FFmpeg normalization shows frames,
  video time and processing speed. An interrupted conversion can leave
  incomplete files. Resume with the same command once the old process stops.
- **Clean comparison videos.** Add `--render comparison` to `analysis run`
  or `analysis.pose_preview`. The [video guide](README.md#before-and-after-videos)
  lists the plain, spotlight, follow, annotated and interpolated views,
  the synchronized before/after MP4 and the local HTML page. Each view has a
  cache record. The original diagnostic renders are still available.
- **Estimated positions.** Green diamonds identify short, bracketed hip and
  ankle gaps in the interpolated view. Frames with estimates never increase
  observed coverage. The two annotated views can match exactly when no gap
  qualifies. Joint RTS smoothing remains optional and off by default.
- **Faster human review.** [Dense labeling](docs/measurement-validation.md#dense-labels-around-reversals)
  freezes a mix of regular frames, a continuous second and candidate turns.
  The OpenCV picker preloads the next frame, hides predictions, saves each
  confirmation, resumes interrupted work and can reopen a completed frame.
  Use `--foot ankle` for both steps on new clips. The macOS launcher targets
  the two prepared development swims.

### Labels included in the repository

Front 01 and Back 01 contribute **2,567 hand-placed points across 428 frames**
for the nose, wrist, shoulder, hip, knee and ankle. The original picker stored
the last click under `foot_index`. The reviewer confirmed the ankle was clicked
on the sampled frames. [The dataset notes](data/motion-labels/README.md)
explain why the original files and corrected ankle copies are both retained,
how frame 32 is handled and which folder to score. [Git attributes](.gitattributes)
preserve the original line endings of the two historical CSVs for hash
verification. The sparse labels are intact.

### Offline experiments

| Area | What changed | What the comparison showed |
|---|---|---|
| [Tracking](docs/auto-seeds.md) | Group small fragments, estimate area from straight swimmers and try extra seeds when position uncertainty rises. | More clean tracks or visible pairs on some clips. Identity still needs review. |
| [Overlapping swimmers](docs/dense-motion-methods.md#which-person-the-model-returns) | Use torso position and consistency over time to choose among two MediaPipe VIDEO candidates. | Matched position error fell on Front and remained high on Back. |
| [Reconstruction](docs/pose-experiment.md#joint-reconstruction) | Fit X and depth independently with linear, quadratic, cubic or Lomb–Scargle-assisted curves. Test hidden blocks and real gaps. | Harmonic fits helped ankle depth on long artificial gaps. Real gaps did not show a consistent benefit. |
| [Confidence and anatomy](docs/dense-motion-methods.md) | Estimate measurement variance from confidence, smooth joint paths and optionally penalize implausible segment lengths. | Different variance models won on the two swims. The anatomical term had mixed effects. |
| [Joint search](docs/dense-motion-methods.md#outer-search-and-controls) | Search tracking, crop, color and smoothing choices. Reuse raw predictions across 20 confidence pairs and 32 trajectory choices. | The best pooled setting lowered training loss by 9.9% and covered only 157 of 476 Back frames. |
| [Validation and reporting](docs/dense-motion-results.md) | Train on each swim separately, freeze the choice and score the other swim. Save trial histories, support flags, per-axis errors, videos and an HTML report. | Mean held-out loss rose by 12.9% for joint search. Keep stable as the default. |

The main score gives normalized position and interval speed equal weight.
It scores supported estimates against human labels and assigns a fixed cost
to unsupported targets. Coverage is reported separately. The two-thirds
minimum and timestamp gap penalty were tested as an alternative ranking.
The [results](docs/dense-motion-results.md#held-out-performance) include all
six comparisons. Two swims from one person provide limited evidence about
future recordings.

### Verification and reproducibility

Run `uv run python -m pytest -q` from the project root. Regression tests cover
conversion progress, comparison caching and rendering, queue generation,
picker controls, reconstruction, tracking, confidence fits, scoring, search
and held-out selection. The [reproduction guide](docs/dense-motion-methods.md#reproduction-and-outputs)
lists the additional inputs needed to regenerate the study. Source footage,
model weights, generated reports, prediction caches and videos stay local.

## Earlier milestones

| Commit | What was already available |
|---|---|
| `15d74a5` · 14 Dec 2026 | [Stable two-pass crops](docs/window-study.md), forward Kalman reach, mild warming, optional RTS, the earlier crop search, gap reconstructions, [mode tests](docs/mode-study.md) and automatic seed trials. |
| `321feba` · 9 Dec 2026 | Direct landmark inference on rotated swimmer crops. |
| `675a581` · 8 Dec 2026 | Resumable analysis with reusable tracking and surface calibration for depth. |
| `be0e94b` · 4 Oct 2026 | Keyframe tracking, review, video export and lens-corrected calibration. |
