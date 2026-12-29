# Dense motion experiment · methods and reproduction

This is the offline development study of two calibrated underwater swims.
The ordinary analysis commands do not use its selected settings. Swim and
orientation are confounded because each orientation occurs once. Both
swims show the same person. Generalization to other swimmers,
pools and cameras requires independent recordings.

## What each result means

- A **clean track** is a found swimmer box with neither conflict nor merge.
  A clean flag can be wrong. The error at the hand labels tests the result.
- An **observation** passes the pose presence cutoff, the individual joint
  visibility cutoff, the image bounds and the eligible clean-track mask.
  Pair coverage uses simultaneous hip and ankle observations on one fixed side.
- **Input support** identifies a measurement, a bracketed gap or an
  unsupported point. The smoother produces estimates even at observations.
  A gap fill never adds an observed frame. A shoulder or hip can remain usable
  when an ankle does not.
- **Supported RMSE** covers predictions that exist. **Matched RMSE** uses
  targets that both methods support. **Selection loss** includes an explicit
  cost for every unavailable target on the frozen label list. Read all three.
- **Interval speed** is the signed change in horizontal hip position divided
  by elapsed time between adjacent hand labels. Every intervening frame must
  be supported. The direction is fixed per recording. A second table uses
  the roughly 10 Hz regular sample only. Neither measure directly validates
  instantaneous acceleration or the change in speed over a kick.

## Labels and clock

The two departures were frames 23 and 39. The 0.15 s guard leaves 32–459
inclusive on Front and 48–523 on Back. Keep the original presentation times,
camera-motion correction, metric pool geometry, surface reference, left
side on Front and right side on Back. Original source sizes are 3840 × 2160.
The fitted coordinates are horizontal pool position and depth below the
surface, both in metres. The labels cover nose, wrist, shoulder, hip, knee
and ankle. Each available joint-time position contributes once, so a joint
with extra missing labels contributes less. Do not count toe and ankle
together. See [label provenance](../data/motion-labels/README.md).

The independent regular sample takes every sixth eligible frame. The single
dense second has 60 consecutive frames near the middle. The remaining
requests were within three frames of candidate turns from an earlier pose
pass. These sets overlap. Score their union once and show the slices separately.
A candidate turn is a sampling hint. Its frame is not independently verified
as a true reversal. Retain the originally reviewed queue because reducing
the set after seeing clicks would change the denominator. The UI uses the
reviewer's own earlier clicks to select a view, hides model coordinates,
prefetches one frame, caches displayed regions and writes answers atomically
on confirmation. The reviewer corrected the coincident labels on Front 41.

## Tracking experiment

A manual click identifies the target. New experiments do not move it.
Foreground detection first removes speckles. The new grouping step acts on
the saved candidates before the swimmer-size test, on lost pilot frames only.
It requires at least three nearby clean centroids within 0.60 s and uses the
nearest five eligible straight references within the same absence-bounded
section, or fewer when necessary. It predicts a camera-corrected center by a
local line. Candidate pieces must be below half the reference area and within
0.65 body lengths horizontally and 0.25 vertically of that center. A group
must pass the existing fragment geometry, have width 0.40–1.15 reference
lengths, total area ⅓–1.5 times reference, and centroid error at most 0.25
lengths. The nearest qualifying union replaces its constituents once.

Reference frames require clean tracking, presence at least 0.90, visibility
at least 0.75 for the complete wrist-to-foot chain, fingertip and nose, and
a 2% span clearance from both crop and video edges. The wrist-to-foot chord
must be at least 96% of the projected chain length. The silhouette has to
agree with that chain. These are screens for likely straight swimmers.
A convincing hallucination can still pass.

The initial area per pass is the median of up to five straight references
from the frozen pilot in pass order. With none, retain the standard area
anchor. A fixed reference uses β = 0. The adaptive reference uses
Â(t) = 0.8 Â(t−1) + 0.2 A(t) on trusted frames whose area is 0.5–2 times
the estimate. The updated value guides the next frame. Both directions are
retrospective. The ordinary size gate and manual absence barriers remain.

Tracking uncertainty uses the existing forward Kalman and backward RTS
posterior for the stabilized centroid. Divide the root sum of the two
marginal variances by median clean box width. A region of at least two
frames above 2%, 2.5% or 3% triggers a search on each side within 0.55 s.
The usual seed checks require a trusted pose, expected direction, nearby
history, unique component, motion agreement and replay gain without new
conflict or loss. The uncertainty is a model output, not a calibrated
probability of tracking the wrong person. There is no posterior beyond the
first and last observations. See [seed rules](auto-seeds.md).

The separate full-clip grouping diagnostic included a pre-swim group on
Front frame 9. For the joint search the grouped policy uses in-interval
groups only. On these files there were none on Front, making it exactly
the adaptive policy there, and all 67 were in the interval on Back. The
pipeline reuses whole replays. It never stitches rows from separate tracks.
No seed at the middle cutoff changed either labeled pilot. The two-pose
experiment and the uncalibrated Back 02 check are separate diagnostics.

## Which person the model returns

The Full LiteRT landmark network takes a single 256 × 256 RGB crop.
It returns one pose score and 39 rows of five numbers, with the first 33
representing landmarks. The separate detector's region proposals do not
provide a second skeleton. The earlier MediaPipe Tasks IMAGE and VIDEO
two-slot archives do. See [mode experiments](mode-study.md).

The original choice uses the center of visible points and the tracked
target. The new nearest rule compares the near-side hip and shoulder
with a reliable LiteRT torso. For selection hints only, a missing guide
can interpolate between reliable endpoints up to 0.75 s apart. The offline
path minimizes squared offsets from the guide plus twice the squared change
in offset across consecutive frames. A dynamic program can change candidate
slots, since the slot index is not an identity. A slot needs visible torso
points. With no usable guide or candidate, keep the original choice.
A lone usable torso may win even if the other returned pose has no visible
torso. Overlaps stay excluded from scored measurements. Hip discrepancies
on excluded frames are separately available in source pixels. Nearby hips
within 10% of median width are a duplicate warning, not proof of identity.

## Error model and fitted skeleton

For each landmark and axis, divide the raw error by the median width of
the eligible clean silhouette. Fit its second moment, which includes squared
bias. The training inputs are the frozen stable pilot before confidence
filtering, restricted to finite in-image positions on clean frames. Fit one
model per part with at least five samples, otherwise use the pooled model.

1. Constant noise uses the average squared residual on that axis.
2. Nonnegative least squares fits R = b₀ + b₁(1−p)ᵅ + b₂(1−v)ᵅ, for
   α = 0.5, 1 or 2. Pose presence p and landmark visibility v enter separately.
3. Empirical bins cross presence cutoffs 0.60 and 0.90 with visibility
   cutoffs 0.50 and 0.90. Shrink each of the nine cells toward its landmark
   mean with five pseudo-observations. Unseen cells use that mean.

Clamp the resulting variance to 0.005²–0.5² in body-length units.
Evaluate predictive calibration on the opposite swim with the average
Gaussian negative log likelihood per pixel axis, ½[log(2πR) + e²/R],
and the fraction of individual residual components within one predicted
standard deviation. Lower likelihood loss is better. The errors can be
biased, heavy-tailed and correlated. These curves give weights, not validated
confidence intervals. Crop-edge distance, three-sample curvature and segment
deviation are saved diagnostics. They were not additional regressors.

The state per joint is stabilized image X, Y and two velocities, normalized
by body length. A sparse batch solution minimizes the same quadratic
measurement and motion residuals as a linear Gaussian smoother. The
constant-velocity transition uses the actual time increment dt. For each
axis the integrated white-acceleration covariance is q² times
[[dt³/3, dt²/2], [dt²/2, dt]]. Initial velocity has standard deviation
2 body lengths/s. The provisional horizontal and vertical q values are
(1.4, 2.2) for nose, shoulder and hip, (2, 3) for wrist, (2, 5) for knee
and (4, 9) for ankle. These remain fixed. Larger vertical values allow faster
kicks. Lower estimated measurement variance gives a detection more influence.

The optional anatomical penalty uses the distance between paired joints
minus its local median from at least five trusted pairs in a centered second.
Standard deviations as fractions of body length are 0.04 for nose–shoulder,
0.05 for wrist–shoulder, 0.025 for shoulder–hip and hip–knee, and 0.05
for knee–ankle. Four successive linearizations introduce the nonlinear
constraint. The squared standardized anatomy term has coefficient 0.8,
with coefficients 1 each for motion and measurement. That does not imply
a fixed percentage of actual influence. Lengths vary with projection and
bending. The links neither enforce rigid joint angles nor create endpoints.

Hard fits use only accepted measurements. Soft fits can use weak raw
observations inside short, trusted brackets. Both stay within the same
0.25 s gap and clean-track rules. A matched variant scores only originally
observed positions and intervals after fitting. The ordinary hip X filter
still operates on the observed runs. See the full per-frame source fields.

## Reconstruction and scoring

The default 0.08 s quadratic smoothing window applies to observed hip X
within each contiguous run. The score captures its consequences. It cannot
estimate an optimal width while that parameter is fixed. Search did not
alter process noise, base measurement noise, interpolation limits,
production kick measurements or the cadence-only fallback.

Each proposal crosses five presence thresholds (0.30, 0.45, 0.60, 0.75,
0.90) and four visibility thresholds (0.30, 0.50, 0.70, 0.90). Each pair
gets direct observations, 16 ordered X/depth combinations of linear,
quadratic, cubic and harmonic interpolation, plus two additional window
sizes for the seven pairs involving a harmonic fit. One weighted smoother
alternative brings the total to 32 per threshold pair, 640 per swim.
One window size is shared when both axes are harmonic. Weighted fitting
is an alternative to those bridges. It does not precede each bridge.

The spectral candidate uses observed ankle depth relative to hip on actual
timestamps. Detrend linearly, scan 0.5 Hz through the smaller of 8 Hz and
half the median sampling rate. Require at least eight points, a non-edge
peak, two cycles, normalized power at least 0.2 and a rival peak ratio no
higher than 0.8 outside one inverse span. No accepted frequency leaves the
harmonic gap unsupported. A fitting window means 0.5, 1 or 2 periods on
each side of the gap. It changes local curve fitting, not the frequency
search itself. Polynomial flanks are fixed at 0.20 s. All nonlinear fits
require eight observations, two on each side and full numerical rank with
a singular-value ratio of at least 10⁻⁵. A linear correction pins endpoints.
No method extrapolates, crosses a bad track or feeds a fill back as evidence.

For the masking diagnostic, remove blocks of 1, 5 and 11 frames across
all joints before hip smoothing and frequency estimation. Score the
hidden center against the human coordinate, conditional on having an
original observation there. Masking occurs after inference and cropping.
Matched rows require every displayed gap method to recover that same point.
Real gaps and induced gaps answer different questions.

For each metric j (position, speed), let T be all available label targets,
U unsupported, and S the sum of squared errors on supported targets.
Position uses both X and depth in a single Euclidean residual. Speed uses
the signed difference between two interval averages. Estimate the stable
pilot's pooled supported RMSE b on training swims only. Set a fixed missing
cost c = 2b. A trial's adjusted RMSE is r = √[(S + Uc²)/T]. Its divisor r₀
is that same expression for the training baseline, pooled before division.
The main loss is √{[(r_position/r₀_position)² + (r_speed/r₀_speed)²]/2},
averaged equally over training swims. This preserves every target in the
denominator and gives no explicit reward for frame count. An unsupported
prediction can still cost less than an exceptionally large error.

The coverage comparison re-ranks the same Bayesian trials. Require at
least two thirds observed hip–ankle pairs on every training swim. Add
λ times the mean distance from each eligible timestamp to the nearest
accepted pair divided by τ, including both ends. λ = 1 and τ = 0.5 s.
Sensitivity re-ranks with cost multipliers 1, 2 and 3, penalty ratios
λ/τ of 0, 1, 2 and 4 per second, and either no gate, two thirds alone,
or two thirds plus spacing no greater than 0.5 s including boundaries.
These are post-hoc checks on the paths actually explored. They do not
simulate all trials an independently optimized penalty could choose.

## Outer search and controls

The baseline uses the existing two-pass stable crop, forward Kalman reach,
mild color and 0.60/0.50 cutoffs. Each color matrix acts on each BGR
pixel independently before rotation, resampling and inference. Let I be
the 3 × 4 identity affine matrix and W have rows (2.10, 0, 0, −335),
(0, 1.56, 0, −116) and (−1.10, 2.40, 0.04, 0). Interpolate
M = (1−w)I + wW, then apply contrast c about 160 before saturating to uint8.
The mild recipe is w = 0.5, c = 1. Applying the transform to the exact
crop pixels is equivalent to applying it to the full frame before cropping.

Nine common starting points include baseline and alternate tracking at mild
color, neutral and warm controls, and four spatial shifts. They precede
512 scrambled Sobol proposals with seed 0. The first six coordinates select
the track (baseline, adaptive or grouped), square expansion (1.02–1.22
times the stable width), forward and downward shifts (−1 to 1), warmth
(0–1) and contrast (0.90–1.20). The two shifts are fractions of half
the extra width. Positive forward follows the swimmer. Positive vertical
is down before rotation. Every square contains the full corresponding
stable crop even at a frame edge. That cannot restore a body part already
outside the source or missed by the pilot. The final two coordinates
choose one of five noise calibrations and anatomical linking off or on.
A seeded permutation distributes these choices over the finite proposals.
Those two coordinates only affect the weighted alternative.

The search minimizes training loss with the existing Matérn 5/2 Gaussian
process, separate length scales, centered and standardized losses, and
a random-walk Metropolis sampler on log hyperparameters. Initial length
scales are 0.25 of the search spans, amplitude 1 and noise 0.08. The
independent log-prior standard deviations are 1 per length, 0.7 and 1.5.
There are 80 burn-in proposals and 32 retained samples with thinning by
three. The proposal scale is 0.32 times prior standard deviation. Use
log-sum-exp minus log sample count to integrate expected improvement.
Discrete choices use numeric codes. Their distances are a modeling
assumption. A short chain and one seed do not establish convergence.

A completed outer proposal counts once. After at least max(60, 5 times
the number of dimensions) proposals, inspect successive blocks of 20.
Require less than 1% relative improvement in each of the last two disjoint
blocks, using each block's own starting incumbent. This is less than
0.05% of the starting loss per trial on average. A window beginning
without a feasible value cannot establish a plateau. Exhaustion is a
separate stop. This heuristic can stop ahead of a later improvement.

The space-filling control uses the same initial points, candidate set,
inner evaluations and realized budget. It maximizes minimum distance
after scaling each coordinate by its range. The legacy Bayesian control
uses its original seven starts and two-dimensional grid (scale 0.95–1.65
by 0.025 and shift −0.12 to 0.12 by 0.01), default confidence thresholds
and tracked single-pass crops. It preserves its own selection objective,
including detection coverage, position, temporal consistency, measurement
gaps and derived errors. Its reference body scale is the existing sparse
nose-to-toe length. The original position component scores its supported
body-joint list, which excludes the nose. That internal score is not
comparable to the dense loss. Re-score its winner with the same dense
targets as every other arm. Keep the unoptimized single-pass control too.

## Leave one swim out

Optimize first on both swims for development. Then train on Front only
and evaluate the frozen choice on Back, and reverse the roles. Fit the
baseline scales, confidence model, optimizer and stop within each training
set. Reuse label-independent raw prediction tensors and per-swim errors
only for the relevant training swims. The held swim keeps its own camera
calibration, human identity seeds, side, guard and end mark. Its hand
positions enter scoring only. The code loads the available snapshots
up front and selects training records explicitly. Holdout selection never
calls the held swim's objective. Save the selection before the held replay.
Report training and held scores in the normalization of the same fold.
This tests transfer between two previously studied swims. No jackknife+
interval, population-level accuracy claim or guarantee about unseen
footage follows from these two folds.

## Reproduction and outputs

### Inputs to retain

The repository includes the code, human inputs and [label provenance](../data/motion-labels/README.md).
Replaying the December study also requires files from the original runs.
The videos and numerical caches are local. Run commands from the project
root in Bash or Zsh with the matching Full task bundle and runtime.

- **Sampling.** Keep the normalized MP4s, `out/<clip>/boxes.csv`, original
  candidate tables and identity marks, calibration and event files, sparse
  labels and corrected ankle labels. Keep `out/<clip>/motion-foot_index.csv`
  and its JSON receipt for each swim. The numerical archive includes copies
  in `sampling/`.
- **Pilot.** The [window and length studies](window-study.md) supply
  `window-tests/<clip>/mild/raw.npz` with its receipt and
  `rts-tests/<clip>/recipe.json` referencing that control. Retain the
  recorded paths and timestamps.
- **Tracking trials.** `out/pose-experiments/reliability/<clip>/` contains
  `track-inputs.json`, `proposals.json`, and the `adaptive/` and `combined/`
  tracks with their raw mild predictions and receipts.
- **Overlap check.** The [mode study](mode-study.md#reproduce) supplies
  `mode-tests/<clip>/recipe.json` and the saved two-person IMAGE and VIDEO
  candidates.
- **Illustrated report.** The report names Front 01 and Back 01 explicitly.
  Its tracking table also reads the uncalibrated Back 02 association results.
  Back 02 contributes no training or held-out labels.

### Rebuild missing tracking trials

Set the paths below even when reusing existing trials. Change `model` to the
actual bundle path. The study directory shown is the original pilot study.

```bash
study=out/pose-experiments/studies/5017a3ea5a05429f06d8/budget-14
model=models/pose_landmarker_full.task
args=(--study "$study" --model "$model" josh_front_01 josh_back_01)
```

Skip the following block when the matching trial files are available. The
replays can run new inference and write reviews. For the Back 02 diagnostic,
use the [original one-click preview](auto-seeds.md#reproduce-the-one-click-comparison-on-josh_back_02)
with `seed.json` at the preview root. Its `review/` directory contains a
different manual track.

```bash
uv run python -m analysis.reliability_study "${args[@]}"
uv run python -m analysis.reliability_replay "${args[@]}" --methods adaptive combined
preview=out/pose-experiments/unlabeled/josh_back_02
extra=(--study "$study" --model "$model" --preview "$preview" josh_back_02)
uv run python -m analysis.reliability_study "${extra[@]}"
uv run python -m analysis.reliability_replay "${extra[@]}" --methods sigma_02 adaptive
```

### Run the comparisons

```bash
uv run python -m analysis.motion_checks "${args[@]}"
uv run python -m analysis.motion_overlap "${args[@]}"
uv run python -m analysis.motion_search "${args[@]}"
uv run python -m analysis.motion_audit "${args[@]}"
```

Substitute the directory names printed by `motion_search` and `motion_checks`
for `STUDY_ID` and `CHECK_ID` below. The optional `motion_audit --tables-only`
skips rendering. Use the full audit for a report with videos.

```bash
uv run python -m analysis.motion_report \
    out/pose-experiments/dense/studies/STUDY_ID \
    out/pose-experiments/dense/checks/CHECK_ID
```

For additional swims, the search requires at least two distinct recordings,
each with its own verified inputs, sampling queue and tracking trials. If a
clip has fragment groups both inside and outside the eligible interval,
the loader requires a new replay restricted to in-swim groups. The current
report template and the recorded two-swim results are specific to these clips.

### Inspect the outputs

The search checkpoint records
every outer decision and corresponding inner grid. Resuming checks the
study fingerprint. Raw arrays are separate from label-dependent grids.
Identical pilot crops retain the original raw files. Every trial grid
includes sums of squares and counts for X, depth, distance and speed.
The calibration file and equations above reproduce both scores.
`ledger.csv` identifies each trial by its key. The per-clip CSV under
`trials/CLIP/KEY.csv` contains the full inner grid. The control's JSON
holds the original objective components. `selection.json` records the
settings to apply. Training and held directories contain observed and
reconstructed coordinates, interval tables, subset scores, hand-label
support, matched comparisons, the raw and filtered predictions and reviews.
The fitted path can differ from a directly supported observation. Green
crosses in a review locate the values actually scored. Diamonds mark
estimates inside gaps. White rings mark human coordinates. An excluded
track can still have a visible raw pose.

### Project sources

- [Decision record](measurement-decisions.md) and [validation conventions](measurement-validation.md)
- [Stabilized windows, reach and color](window-study.md)
- [Legacy crop and axis comparisons](pose-experiment.md)
- [Dense data loader](../analysis/motion_inputs.py), [prediction bank](../analysis/motion_bank.py)
  and [grid evaluator](../analysis/motion_scores.py)
- [Search and stop](../analysis/motion_search.py), [Bayesian acquisition](../analysis/search.py)
  and [replay](../analysis/motion_audit.py)
- [Confidence calibration and smoothing](../analysis/confidence_fit.py),
  [tracking variants](../analysis/tracking_trials.py) and [two-slot selection](../analysis/overlap_study.py)
