# Offline pose and reconstruction experiment

This study leaves the production extractor settings, measured speed, event definitions,
manual review and cadence-only fallback intact. See the [decision record](measurement-decisions.md)
and [measurement guide](measurement-validation.md). The numerical settings below are
experimental. No study writes to the standard pose, event or measurement files.

Throughout this report, **production** labels the original single-pass `tracked`
control. The later [window study](window-study.md) led to the two-pass
`stable` default for `run`. The experiment retains the original control so
its normalized errors stay comparable.

## Reproduce a study

Start with a normalized video, its track, matching metric calibration including depth,
saved side and eligible interval, hand labels, and the tracked Full model. Use each
recording's own geometry. The example reserves a separate recording for a frozen check.

```bash
uv run python -m analysis experiment-pose CLIP_A --holdout CLIP_B \
  --model models/pose_landmarker_full.task --trials 14 --seed 0 \
  --presence .30 .45 .60 .75 .90 --visibility .30 .50 .70 .90 \
  --gap-weight 1 --tau .5 --missing-cost 2 --bridge-seconds .25 --mask 1 5 11
```

Give multiple training clip names together. Repeat `--holdout` for additional unseen swims.
Identical normalized videos are rejected even if renamed. The study saves the selection
before reading holdout labels and keeps the same thresholds, error scales and missing
costs for all holdouts. Choose the grid and loss on development clips before using
a final holdout. Reusing that holdout for another selection makes it development data.

### Reviewing a run

Every `experiment-pose` run writes silent H.264 videos beside the trajectory tables,
in `training/<clip>/reviews/` and `holdout/<fingerprint>/<clip>/reviews/`.
`index.json` maps each arm to its video. Identical raw crops and confidence cutoffs
share a video. This covers production, the control and each selected prediction set.
Resuming verifies the video receipts and regenerates missing or changed reviews.

Each video shows the actual square sent to the model before rotation, with the
source frame number and timestamp. Playback uses the clip's nominal frame rate.
Frames outside the interval and excluded tracks have a status label. If no crop
exists, the review displays the full colour frame. Yellow and pink mark left and
right landmarks passing the selected confidence cutoffs. Hollow grey points show
filtered predictions. Those colours describe the network output, independently
of tracking quality. White rings show available manual labels and an orange arrow
points toward a label outside the crop. Green diamonds marked EST indicate
short linear estimates of the selected hip or ankle in the review. They are
independent of the estimator used to score the trial. Only detected joints
form the skeleton.

### Experimental crop guidance

To repeat the marked-interval comparison, supply the tracked model path and run

```bash
uv run python -m analysis experiment-pose josh_front_01 --holdout josh_back_01 \
  --model models/pose_landmarker_full.task --trials 14 --seed 0 --guided-crop all \
  --presence 0 .1 .2 .3 .45 .6 .75 .9 --visibility 0 .1 .2 .3 .5 .7 .9 \
  --gap-weight 1 --tau .5 --missing-cost 2 --bridge-seconds .25
```

Omit `--guided-crop` for the original experiment. The guided arms use one fixed,
unfiltered production pass shared across all spatial trials. The initial pass is
already required to score production. The two-parameter control, production
normalization, measurement side, eligibility, visibility grid and gap scoring
are unchanged. The experimental arms have the same number of spatial trials.
Their raw cache and study histories are separate. For guided runs, `control/crops/`
contains the control trials and `components.csv` describes the guided search.

The guide is retrospective. It uses nearby and later frames within that video.
It has no access to labels, selected confidence pairs or reconstructed trajectories.
All numerical cutoffs below are provisional and belong only to the crop experiment.

- `reach` uses the 75th percentile of the silhouette's robust horizontal span
  within 0.6 s either side, excluding missing, merged, conflicting and edge-clipped
  boxes. It uses at least five spans and learns a wrist-to-toe scale from at least
  eight complete first-pass poses using the 85th percentile of reach/span. The
  pilot side has the most complete detections. The pilot uses pose confidence
  0.30 (0.60 for reference frames) and visibility 0.50.
- `motion` adds separate horizontal and vertical speed checks relative to the
  shoulder/hip midpoint, using elapsed presentation time and local reach. Each
  new point can contribute immediately. The ankle and toe have more vertical
  allowance than the torso. See `RATES` in `analysis/crop_guidance.py`.
- `anatomy` adds segment checks to reach alone. Compare projected segment lengths
  to 55–155% of their typical proportions. Check joint order and flag wrist-to-toe
  spans below 60% or above 130% of expected reach.
- `all` combines the three. An unreliable knee or ankle also disqualifies that
  foot as a crop anchor. With one end available, reserve the estimated reach
  toward the other end. With neither, use a reliable torso or the ordinary track.
  Shift first and enlarge only as needed, including a 5% margin. Carry bounds with
  the track through weak pilot detections for at most 0.15 s on a clean track.
  No predicted extension beyond the video creates an observation.

Inspect `crop-guidance.csv` for the pilot anchors, rejected points, inferred
bounds and possible video-edge clipping. The raw cache contains the final crop
used on every frame. The guide never removes measured joints or changes the
production speed, kick or cadence definitions.

### Search and cache

- The control uses the existing two-dimensional EI–MCMC optimizer with its original
  objective, weights and fixed confidence thresholds. Production uses scale 1.25,
  both shifts zero, pose presence 0.60 and landmark visibility 0.50. Both are rescored
  with the experimental objective using the direct estimator.
- Each experimental EI–MCMC arm optimizes scale 0.95–1.65 by 0.025, horizontal shift
  −0.12 to +0.12 by 0.01 and vertical shift −0.12 to +0.12 by 0.02. Positive shifts
  point forward and down, respectively, in fractions of the crop before rotation.
  The three estimator arms and the maximin comparison share nine initial settings
  including production. A budget of 14 leaves five adaptive choices per arm.
  The two-dimensional control retains its original seven initial settings.
- At each crop the entire presence × visibility grid is evaluated. Minimize the
  mean clip loss with one common threshold pair. Each clip must independently have
  clean, observed same-side hip and ankle pairs in at least two thirds of eligible
  frames. Reconstruction never increases this count. A crop with no qualifying pair
  is ineligible. For proposing the next point only, the GP uses the worst feasible
  loss so far (zero if none), plus one and the smallest worst-clip coverage deficit.
  A failed search has no winner. Controls are always reported.
- One compressed array file under `out/pose-experiments/raw/` per recording and
  crop preserves source frames, presentation timestamps, crop boxes, pose scores,
  image and world tensors before filtering. Missing inference stays missing.
  The receipt verifies video, track, model, implementation, timestamp and output
  hashes. Different thresholds, labels, masks and objective weights reuse inference.
  A changed scoring recipe separates studies. Rerunning the same command reuses
  completed crops and deterministically replays the acquisition history.

### Measurement and loss

1. Fix side and eligible source frames, including the push-off guard. Use video
   presentation times from ffprobe, relative to frame one. Reject invalid alignment
   or non-increasing timestamps. Subtract camera motion from both labels and predictions
   and use the same pool calibration.
2. Use **all placed points** in that interval, including frames excluded by confidence
   or track quality. Position error is Euclidean distance in horizontal position and
   depth, in metres. A mark explicitly labelled invisible has no position target.
   Speed compares mean forward displacement per elapsed second between every consecutive
   pair of placed hip labels. The predicted path must cover the entire closed interval.
   Hip availability alone suffices. A gap can invalidate a speed even when both
   endpoints are present. These comparisons cannot validate instantaneous speed.
3. Let each missing target cost a fixed residual `c`, initially twice the supported
   production RMSE for its quantity, pooled on the training clips. For each metric
   compute `sqrt((supported SSE + missing count × c²) / total targets)`. The production
   values with the same costs give fixed `a₀` and `s₀`. They must be positive with
   real support. This is a penalty convention. The separate supported RMSE and
   comparisons restricted to shared targets show the actual measured residuals.
4. For each eligible timestamp compute its absolute distance to the closest accepted
   clean pair. Include the leading and trailing gaps. Let `D` be the arithmetic
   mean of those distances in seconds, `G = D/τ`. Score each clip with
   `sqrt(((a/a₀)² + (s/s₀)²)/2) + λG`. With no observations the distance and score
   are undefined and the setting fails coverage. Only `λ/τ` affects the objective.
   The hard comparator requires the largest spacing between observations or from
   either boundary to the nearest observation to be at most 0.5 s.
5. Compare the unchanged direct estimate, linear interpolation and a Lomb–Scargle
   assisted fit. All retain the existing 0.08 s run-wise quadratic hip smoothing.
   Reject long gaps, extrapolation and bridges across lost, merged or conflicting
   tracks. The maximum time **between bracketing observations** starts at 0.25 s.
   Only original samples support a fit. No method constructs a measured event.

Lomb–Scargle estimates frequency from detrended observed ankle depth relative to
hip at the original timestamps. A local linear trend plus sine and cosine at that
frequency fits each coordinate using up to one period on either side. Linear
interpolation of endpoint residuals anchors each bridge. Provisional screens require
at least eight observed pairs, two cycles, a peak inside the 0.5–8 Hz scan capped
by half the median sampling rate, normalized power ≥0.2 and rival power ratio ≤0.8
outside one inverse span. Each local fit needs at least eight original points, two
on each side, and a well-conditioned full-rank design. A failed screen leaves gaps
unsupported. These screens do not validate cadence. See [VanderPlas on the
Lomb–Scargle periodogram](https://arxiv.org/abs/1703.09824).

### Inspect the outputs

Under `out/pose-experiments/studies/<fingerprint>/`, `recipe.json` identifies the
inputs and `crops/` contains per-joint errors, all coverage counts, spectral evidence
and the raw file references. Each `budget-<n>/` contains the following files.

| File | How to use it |
|---|---|
| `selection.json` | Compare the independent search histories, training-only scales and selected settings. |
| `report.json` | Inspect each clip, including paired estimators at the same settings and shared-target comparisons with production. |
| `components.csv` | Inspect every evaluated crop, threshold pair, estimator and clip, with loss components, counts, supported errors and penalties. |
| `thresholds.csv` | Compare feasibility and best and median loss for each pair across the union of tested crops. |
| `sensitivity.json` | Rerank that union with the hard gate on or off, varying λ/τ and missing costs. These are post-hoc checks with no extra acquisition budget. |
| `training/<clip>/` | Inspect trajectories and labelled-interval speeds with observed, reconstructed or unsupported provenance. With `--mask`, inspect errors after hiding one block at a time before smoothing and fitting. |
| `holdout/<fingerprint>/` | Check the locked choices and per-clip regressions on separate swims. |

## Preliminary front swim

The development interval was frames 48–592 of `josh_front_01`, using the left side.
The isolated test input assumed the swimmer was already clear of push-off. The wall
timing and end frame are unconfirmed. This interval must stay separate from normal
intake. The 545 frames contain 34 placed noses, 36 hips and 36 toes. Hip labels
are 14 frames (about 0.234 s) apart. There are no placed ankle labels.

The local reproduction command uses the separate test interval in
`out/pose-experiments/development/events/josh_front_01.json`. The video, model,
test interval and study outputs are local inputs and artifacts.

```bash
uv run python -m analysis experiment-pose josh_front_01 --model ../pose_landmarker_full.task \
  --events-dir out/pose-experiments/development/events --trials 14 --seed 0 --mask 1 5 11
```

The first grid covered 36 unique crops and 20 threshold pairs, or 720 configurations.
The two-parameter control chose production. The following table uses the provisional
λ = 1, τ = 0.5 s and twice-baseline missing cost. The two RMSE columns include the
fixed missing costs. The last two counts show supported targets, including bridges.

| Method | Clean pairs / 545 | Position (m) | Interval speed (m/s) | Normalized error | G | Loss | Points / 106 | Speeds / 35 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Production and two-parameter control | 394 | 0.10705 | 0.11542 | 1.00000 | 0.14504 | 1.14504 | 84 | 17 |
| Three-parameter EI, direct | 391 | 0.10564 | 0.10884 | 0.96512 | 0.13077 | 1.09590 | 78 | 19 |
| Three-parameter EI, linear | 394 | 0.10852 | 0.10330 | 0.95621 | 0.10598 | 1.06219 | 89 | 26 |
| Three-parameter EI, Lomb–Scargle | 394 | 0.10858 | 0.10339 | 0.95684 | 0.10598 | 1.06281 | 87 | 25 |

The direct search selected scale 1.125, forward shift −0.03, vertical shift zero,
presence 0.30 and visibility 0.50. Both reconstruction searches selected scale 1.05,
zero shifts and both thresholds at 0.30. Maximin found the same reconstruction
settings among the shared initial crops. Its direct loss was 1.10553. This small
budget gives no evidence of a Bayesian advantage for reconstruction.

At the linear setting, 81 points and 21 intervals were observed, eight points and
five intervals reconstructed, and 17 points and nine intervals unsupported.
On 17 speed intervals shared with production, RMSE fell from 0.07238 to 0.06471 m/s.
On 84 shared positions, RMSE rose from 0.08404 to 0.08841 m. At these exact settings
the direct loss was 1.10553. At the production settings both bridging methods
increased loss to 1.15706 despite supporting eight additional speed intervals.

Only 302 configurations met the two-thirds floor and none also met the hard
half-second requirement. Even the smallest maximum spacing was 0.617 s. Production
missed the last 63 frames and the selected linear fit missed the last 52. The
continuous penalty made it possible to compare these runs but did not resolve
the outage. At visibility 0.90 none passed the floor. Removing the gap penalty
changed the pooled Lomb–Scargle winner to production geometry with thresholds
0.75 and 0.70. Reducing the cost of an unsupported target to one supported RMSE
also changed its preferred settings. These rankings depend on unvalidated choices.

### Masking check

For each labelled frame with at least one observed production target, hide one
centered block before all fitting. Compare with the human labels at its center.
The unmasked column is a reference on the same points. The masked direct estimator
cannot supply a center point.

| Block (frames) | Recovered linear / Lomb | Shared points | Unmasked RMSE (m) | Linear RMSE (m) | Lomb RMSE (m) |
|---|---:|---:|---:|---:|---:|
| 1 | 84 / 84 | 84 | 0.08404 | 0.07513 | 0.07519 |
| 5 | 84 / 84 | 84 | 0.08404 | 0.07618 | 0.07671 |
| 11 | 75 / 72 | 72 | 0.07136 | 0.07692 | 0.07434 |

The two methods trade support for accuracy on longer blocks. Masked points come
from the same recording and repeated timestamps. This check supplies no evidence
about transfer to a new swimmer or the accuracy of instantaneous speed.

### Threshold stress test

Both reconstruction searches hit the lower edges of the initial confidence grid.
A second study repeated the full search with three additional levels on each axis.
Zero is an intentional stress test that disables the corresponding confidence filter.

```bash
uv run python -m analysis experiment-pose josh_front_01 --model ../pose_landmarker_full.task \
  --events-dir out/pose-experiments/development/events --trials 14 --seed 0 \
  --presence 0 .1 .2 .3 .45 .6 .75 .9 --visibility 0 .1 .2 .3 .5 .7 .9
```

The wider search tested 35 unique crops × 56 pairs. Of 1,960 settings, 1,248
passed the coverage floor and 181 also passed the half-second rule. Of those 181,
170 had presence set to zero and 11 had presence 0.10. No higher presence
threshold passed both requirements on this grid.

**All three EI searches selected scale 1.05, zero shifts and both filters off.**
They tied at 0.98098 loss with 491 clean pairs and no reconstructed labels.
The normalized error was 0.96518 and the gap term was 0.01580. On the 84
positions shared with production, RMSE increased from 0.08404 to 0.08926 m.
On the 17 shared speed intervals it fell from 0.07238 to 0.06429 m/s.

The last placed hip is at frame 547. All 45 remaining frames counted as accepted
pairs even though 43 had pose presence below 0.01, including 40 below 0.001.
This is visible in the raw array's `presence[547:]`. No position or speed target
penalizes mistakes in that region. In the wider study's pooled retrospective
comparison, setting λ to zero changed the linear and spectral selections to
presence 0.20 and visibility 0.70. The half-second gate alone does not ensure
trustworthy observations. Keep both gap policies experimental.

### Second recording and remaining evidence

This early diagnostic froze each selected crop and confidence pair and
compared observed right-side positions on all 617 frames of `josh_back_01`.
At the time, the recording had already informed development and lacked a
matching calibration and wall timing. The table therefore reports pixels.
The study's local `back-development.json` gives pixel residuals against the placed
nose, hip and toe after clean-track and confidence checks. No bridging was used.

| Frozen front settings | Clean pairs | Points / 118 | Pixel RMSE on supported points | Shared points | Production / candidate RMSE on shared points (px) |
|---|---:|---:|---:|---:|---:|
| Production and control | 288 | 59 | 23.11 | 59 | 23.11 / 23.11 |
| Initial direct | 299 | 58 | 19.51 | 55 | 23.45 / 19.58 |
| Initial linear and Lomb | 284 | 51 | 21.49 | 50 | 24.11 / 21.60 |
| Wider grid, both filters off | 389 | 76 | 26.76 | 59 | 23.11 / 21.61 |

The filters-off configuration also reported two points explicitly marked invisible.
Even its 389 clean pairs fall short of two thirds of the whole back recording.
No production change follows from these checks.

Both recordings now have their own calibration and marked interval. The
confirmed departures at Front 23 and Back 39, followed by the 0.15 s guard,
give **Front 32–459** and **Back 48–523** inclusive. The earlier request for
Front labels on frames 480–592 would sample after the underwater swim ended.
The [dense study](dense-motion-results.md) used the guarded intervals and
[six-point labels](measurement-validation.md#dense-labels-around-reversals).
Its losses use different targets and normalization. Keep the pixel table for
historical comparison and reserve a fresh calibrated swim for validation.

## Joint reconstruction

The experimental flag `experiment-pose --joint-reconstruction` lets one
Bayesian search choose the crop while an exhaustive inner grid chooses the
confidence cutoffs and reconstruction method together. The four choices per
axis give 16 ordered pairs, plus a direct control. For example,
`quadratic_lomb` uses a local quadratic for distance X and a Lomb–Scargle
assisted fit for depth Y. A single name applies the same model to both axes.
Each fit is computed once and reused for mixed pairs. A reconstructed
position requires support for both coordinates. Maximin gets the same
inner choices. Both share the established loss, coverage rules and
training-only normalization. The two-parameter control still uses the
original objective. Omitting the flag retains the separate searches.

Local quadratic and cubic least squares use observed samples within 0.20 s
outside each gap boundary, with centered, rescaled presentation times.
As in the harmonic method, a linear correction makes the curve meet the
measured endpoints exactly. Fits need eight observations, two on each side,
and a well-conditioned full-rank design. No method crosses tracking failures,
extrapolates or earns extra observed coverage. The default maximum bracket
span is 0.25 s. The polynomial window is provisional. These changes leave
production speed, kick timing and cadence unchanged.

### Validate X and Y without rerunning the detector

For the two recorded development swims, use the frozen forward-length,
mild-color controls from the [window study](window-study.md). The model
path verifies the cached inputs. The command uses the saved tensors.

```bash
uv run python -m analysis.axis_study josh_front_01 josh_back_01 \
  --study out/pose-experiments/studies/5017a3ea5a05429f06d8/budget-14 \
  --model models/pose_landmarker_full.task
```

Each `out/pose-experiments/axis-tests/<clip>/<fingerprint>/` contains

- `natural.csv` with each ordered pair's supported X and depth errors, total
  loss, speed errors, support counts and gap terms. The method directories
  record each trajectory, observation source and speed interval.
- `masked.csv` with one block removed at a time across **all** joints before
  smoothing and frequency estimation. `matched.csv` restricts error comparisons
  to the same originally observed labeled targets recovered by all four
  methods. It reports separate hip and all-landmark comparisons in cm.
- `drift.csv` and `drift-targets.csv` with whole-swim shape checks. Each
  interior hip click is withheld in turn and predicted from the other clicks.
  This tests whether a curve describes a swim. It cannot measure performance
  on an unseen recording or supply the detector with manual labels.
- `hip-axes.png` and `review.mp4` with a synchronized crop, linear review
  markers and a graph. The dashed display trend uses all hip clicks. Use
  the withheld-click errors for quantitative comparisons.

### Development results

For a single hidden block of 11 frames at a time, the common targets were
21 of 24 tested hip labels on Front 01 and 9 of 19 on Back 01. Horizontal
and depth RMSE are in cm, with lower values better.

| Method | Front X | Front Y | Back X | Back Y |
|---|---:|---:|---:|---:|
| Linear | 3.51 | 4.22 | 3.77 | 2.96 |
| Lomb–Scargle | 3.64 | 3.68 | 4.88 | 2.18 |
| Quadratic | 3.47 | 3.89 | 3.52 | 2.49 |
| Cubic | 3.51 | 3.88 | 4.44 | 2.59 |

Quadratic X with harmonic Y gave combined hip RMSE of 5.06 and 4.14 cm.
The earlier linear X with harmonic Y gave 5.08 and 4.36 cm. Differences
at one and five hidden frames were smaller and the ranking varied. Linear
recovered one additional 11-frame front target. The matched comparison
excludes that point.

For whole-swim hip trends, withholding one click at a time gave line /
quadratic / cubic depth RMSE of 10.85 / 7.47 / 7.13 cm on Front and
7.70 / 7.52 / 7.72 cm on Back. Corresponding X errors were 11.41 / 3.69 /
2.56 cm and 13.32 / 5.36 / 3.18 cm. The broad trajectory can curve even
when the preferred local gap model is different.

On natural gaps, Front gained three position targets and one speed interval,
all involving frame 43. The quadratic X / harmonic Y loss increased from 0.941
to 1.311. Back gained no scored targets and tied at 1.253, below the coverage
floor. Both clips influenced development. The subsequent [dense search](dense-motion-methods.md)
expanded the 17 choices here to 32 by varying the spectral window and adding
confidence-weighted smoothing. See the [held-out results](dense-motion-results.md)
and [remaining validation work](experiment-queue.md).
