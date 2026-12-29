# Measuring a swim and checking the results

The [decision record](measurement-decisions.md) defines the measurements. Use
`uv run python -m analysis run CLIP` for everyday work. The commands below for
labelling, testing, and tuning are separate. None changes the production crop.

## Reading the tables

The four measurement files stay in `out/<clip>/`. Frame 1 is time zero. The
eligible interval starts at the later of the chosen start and the end of the
wall guard, independent of the swimmer seed. The end frame is inclusive.
Choose `--already-swimming` only for footage starting clear of push-off.

- **Forward speed.** Read `hip_speed_m_s` in `kinematics.csv`. The separate
  `speed_m_s` is the silhouette baseline. The fixed-side hip is corrected for
  camera translation and mapped through this recording's calibrated ruler and lens.
  A quadratic local fit smooths each uninterrupted position run, then local
  differences are signed by swim direction. The inherited nominal window is
  0.08 s, rounded to an odd frame count. Runs with fewer than five fit samples
  use raw positions. An isolated position gives no speed. The two window columns
  give the inclusive union of source frames for each difference, including smoothing.
  Check `edge`, `short_run` and `unavailable` separately from `centered`.
- **Within-event speed change.** In both event tables,
  `delta_v_m_s = exit_hip_speed_m_s - entry_hip_speed_m_s`. A smaller negative
  value in magnitude means less speed lost. Each endpoint has its own quality
  and window. `delta_mean_hip_speed_m_s` still compares means across contiguous
  comparable events. Raw hip depth and relative ankle depth are positive downward.
  Sample phase and cycle IDs include the start and exclude the end, so a shared
  turn belongs to the next event. Each event row includes both boundaries.
- **Timing and size.** For the same side throughout, a shallow → deep → shallow
  sequence of ankle depth minus hip depth gives a downkick followed by an upkick.
  The intervening turn is `deep_frame` and `deep_s`. Directions refer to the
  surface on either orientation. Vertical speed is the magnitude of the phase
  excursion divided by duration. `kick_size_m` is the range of the filtered
  relative depth over the full cycle. `kick_size_height_ratio` uses the standing
  height of the saved swimmer profile. Height is optional.
- **Body wave.** The experimental match uses absolute calibrated depths of
  hip and ankle. Subtract each trajectory's line between cycle endpoints.
  Require one distinct, supported interior deep maximum on each curve, using
  the existing prominence setting as a provisional screen. Omit flat, missing,
  multiple or half-cycle-ambiguous matches. This avoids pairing across the
  shallow seam. The absolute ankle maximum can differ from `deep_frame`.
  `hip_ankle_lag_s` and `hip_ankle_lag_fraction` are positive when the ankle
  follows. Inspect the matched frames, times and `lag_status`.
- **Coverage.** Divide `pose_frames`, each value in `joint_frames`,
  `observed_pair_frames`, `hip_and_ankle_frames` and `speed_frames` by the
  same `interval_frames`. These count any returned pose, individual visible
  in-image points, a visible same-side pair, a pair on a clean track, and
  usable hip speed respectively. A hip alone supports speed. The side is
  chosen by clean pair count with hip availability as tie-breaker and saved
  after measurement unless selected explicitly. All extracted landmarks remain
  in the original pose CSV. A lower two-sided step cost after swapping left
  and right triggers `possible_side_swap`. Genuine limb crossings can trigger
  it. Inspect this flag, camera fills, surface contact and ruler extrapolation.
  None of these diagnostics relabels the swimmer.

These are **retrospective** estimates. Even entry speed can use later frames.
The association checks never claim performance at kick entry. An entry predictor
would need past-only tracking, filtering and features. Within-cycle travel
divided by duration would simply reproduce the mean speed.

## Optional timing corrections

A reviewer can give a known time at intake, reopen the clip at a gap, or remove a mark.
Replace the example frame and side with observations from the actual footage.

```bash
uv run python -m analysis run CLIP --side left --mark-turn 120 deep
uv run python -m analysis run CLIP --review-turn 120 --step-seconds 0.2
uv run python -m analysis run CLIP --remove-turn 120
```

Left/right step a frame, up/down jump and **j** edits the jump in seconds.
**d** or **s** selects deep or shallow. Enter saves, Escape skips, and
Backspace followed by Enter removes the starting mark. To move a turn, start
at the old frame and select the new one. The video hash, side, frame, kind,
source and any replaced frame are stored in `data/events/<clip>.json`.
`automatic_turn`, `turn` and `turn_source` preserve the original and resolved
evidence. Reanalysis updates measurements and the gap list while retaining
pose inference. Raw pose videos have no event overlay.

An observed turn time can bound a phase if the interior remains supported.
A missing ankle at that frame leaves excursion and full-cycle size unavailable.
A missing hip also leaves that endpoint speed unavailable. Both cycle-end hip
speeds can still support Δv if only the middle turn is missing. A time mark
does not fill a missing sweep, tracker conflict or merge. The inherited
0.06–1.0 s duration screen and 0.04 m minimum excursion remain provisional.

## Dense labels around reversals

The optional `label-motion` command expands existing hand labels. It uses a
frozen pose pass to choose review frames. Only the reviewer supplies positions.
The ordinary `run` command and `data/labels/` stay unchanged.

For a **new swim**, start with the [normal setup](../README.md#quickstart).
This example uses `data/raw/swim_03.mov` and the swimmer's anatomical left
side. Substitute the actual name and side. Mark the departure during setup
and confirm the underwater interval independently of the pose predictions.
Replace the three example frame numbers with 1-based frames inside that
interval. The starter labels must include at least one visible hip on the
selected side after the guard.

```bash
clip=swim_03
side=left
uv run python -m analysis run "$clip" --model models/pose_landmarker_full.task --side "$side"
uv run python -m analysis mark-swim "$clip"
uv run python -m analysis label "data/normalized/$clip.mp4" --frames 180 240 300 --landmarks "${side}_hip"
```

With the track, calibration, timing, initial labels and matching `poses.csv`
and receipt in place, prepare the frame list **once**. Keep the resulting
`out/<clip>/motion-ankle.csv` and its JSON receipt. Repeat only the last
command to resume labeling. In a new shell, set `clip` again first.

```bash
uv run python -m analysis label-motion "$clip" --foot ankle --prepare
uv run python -m analysis label-motion "$clip" --foot ankle --fast
```

For an existing crop study, add `--windows-root PATH/TO/window-tests` to
the preparation command. This reads each clip's verified `mild/raw.npz`.
On macOS, `./Label-Motion.command` is specific to the already prepared
Front 01 and Back 01 ankle queues. It uses `--fast` to keep a single OpenCV window per clip,
preload the next frame and redraw just the visible image when zooming.
Image coordinates stay at source resolution. The command without `--fast`
keeps the original Matplotlib picker available.

To correct an answer, run `./Label-Motion.command --review-frame 41` with
the desired frame number. This opens that frame of the first clip even
if complete, then resumes the remaining queue. Use the CLI with just
`josh_back_01` to revisit a Back frame. Reopening loads only human answers.

- Click to place the highlighted point. P and N move between points.
  S marks a hidden point. A marks the remaining unanswered points hidden.
- U undoes the last edit. C clears the requested points on this frame
  for re-entry. B goes back one frame in the current work list.
- Press Enter to save this frame and advance. Escape stops without saving
  unconfirmed edits. Resume with `./Label-Motion.command` alone.
- Use + and − or scroll to zoom, drag to pan, R for the full frame and F
  to return to the initial view. The starting view follows earlier hand clicks.

The launcher requests nose, near-side wrist (hand reference), shoulder, hip,
knee and ankle. Click the center of the ankle joint where the lower leg meets
the foot. Mark it hidden if you cannot locate it. There is no foot-angle
measurement. When running the Python CLI directly, pass `--foot ankle` for
both preparation and labeling. The CLI alone still defaults to `foot_index`
for earlier labeling sessions. The source pose model still outputs all landmarks.
`--pair-only` requests just the hip and selected foot point.

| Subset | Sampling |
|---|---|
| `centers` | Candidate deep and shallow frames in hip depth, ankle relative to hip and, when requested, foot tip relative to hip. |
| `turns` | Every candidate plus three frames on each side inside the eligible swim. |
| `regular` | Approximately 10 frames per second, regardless of tracking or pose quality. |
| `dense` | One continuous second centered in the interval, including missing detections. |
| `all` | Default union of turns, regular and dense, once per frame. |
| `full` | Every eligible frame, including tracking failures. |

Use `--subset centers` for a short first session. Center selection uses the
existing smoothing and prominence settings. Predicted extrema only nominate
frames. Never use their timing as manual event labels. Foot-tip timing can
differ from ankle timing. Existing kick definitions still use ankle depth
relative to the hip. A turn observed during a tracking failure can be added
by reviewing the full interval.

The first saved frame starts a separate hand-labeled CSV in
`data/motion-labels/ankle/` for the launcher, retaining compatible prior
answers. The earlier `data/motion-labels/foot_index/` dataset stays separate.
The sidecar identifies the source video, original labels, side and point set.
For a separate crop experiment, pass `--labels-dir data/motion-labels/ankle`
to `experiment-pose`. The [two-swim study](dense-motion-methods.md#reproduction-and-outputs)
has its own runner and requires the [original sampling queues](../data/motion-labels/README.md).
Adding clicks alone does not add a validation fold to that study.
Keep the queue frozen across trials. Report the regular subset separately
from the oversampled turns to assess ordinary performance. Dense adjacent
clicks can amplify noise in speed estimates, so keep the original speed
intervals available for comparison.

## Evaluation workflow

Use a saved, receipted pose file. Whole-clip diagnostics can also inspect
the earlier tracked results without making assumptions about the wall.

```bash
uv run python -m analysis validate-pose josh_front_01 --whole-clip --poses out/josh_front_01/tracked/poses.csv
uv run python -m analysis validate-pose josh_back_01 --whole-clip --poses out/josh_back_01/tracked/poses.csv
```

For metric work, first run each clip with its own calibration and departure.
Use the [separate picker](#dense-labels-around-reversals) for additional
traces on existing studies. Editing the original sparse labels invalidates
the frozen queues. The following `validate-pose` checks use `data/labels/`.

```bash
uv run python -m analysis validate-pose josh_front_01 --mask 1 2 6 --windows 0 0.08 0.14 --visibility 0.5 0.7
uv run python -m analysis validate-pose CLIP_A CLIP_B CLIP_C
```

Include clear cycles, glides, surface approaches, overlap, real losses and
suspected swaps. Check the back swim near frames 64–66. Click wrist, index
and shoulder separately to test streamline endpoints. Sparse toe clicks
cannot validate ankle motion. Review labels before interpreting a derived
reference, which runs the same measurement definitions on hand positions.

Reports in `out/validation/` preserve hashes, interval, side, counts, mean
absolute error, signed bias, matched/missed/extra events, speed, acceleration,
timing, cadence, size, Δv and lag errors. Matches maximize summed frame overlap
one-to-one with the same phase identity. Zero overlap cannot match. Inspect
timing errors even for matched events. Zero comparisons means unknown accuracy.

The mask experiment removes individual blocks at phase midpoints and turns,
tests ankle loss, whole-pose loss, merges, side substitutions and known turn
times, and leaves unrelated natural gaps unchanged. `masked` measures model
self-consistency. `masked_labels` uses labelled sequences when available.
`real_gaps` compares a proposed bridge to the direct run and to available
labels. The evaluation-only bridge interpolates relative depth between clean
observations if two observations on each side agree in direction. Initial
proposals are 0.05 s maximum, visibility at least 0.5 on both joints, and a
maximum slope ratio of 2. Vary `--bridge-seconds`, `--bridge-visibility` and
`--slope-ratio`. Judge timing, speed, size and lag separately. No proposal
authorizes interpolated coverage or production gap filling.

For multiple swims the report fits ordinary least squares for Δv with entry
speed and depth, then adds frequency and size. A separate comparison adds lag
fraction to those four variables. Each comparison uses identical complete
cases and leaves out a whole clip at a time. A positive `mae_reduction_m_s`
means the added features reduced held-out error. Insufficient data or rank
leaves the comparison unavailable. Reserve fresh swims for final assessment.

## Comparing crops

```bash
uv run python -m analysis tune-pose CLIP_A --holdout CLIP_B --model models/pose_landmarker_full.task --trials 24 --seed 0
```

Both clips need their own calibrated intervals and labels. The tracked CPU
backend decodes once into a temporary disk cache, uses the same crop windows,
rotation and full-image projection as extraction, and evaluates the same
anatomical side and frames across all candidates. The initial seven settings
include the original single-pass control at scale 1.25, shift 0, presence 0.6 and visibility 0.5.
The search grid covers 0.95–1.65 scale and −0.12 to +0.12 forward shift.
The two methods share the initial results and have the same trial budget.
Maximin spreads samples over normalized axes. EI–MCMC uses a Matérn-5/2 GP
and Metropolis sampling over the two log length scales, amplitude and noise.
It combines 32 retained LogEI values by log-sum-exp minus log sample count.
These short chains are exploratory. Repeat across seeds before drawing conclusions.

The provisional loss averages clips equally. Each clip starts with its fraction
of missing visible hip–ankle pairs. Settings may override the experimental
`tuning_weights` map. The initial coefficients below are for comparisons only.

| Component | Coefficient | Definition |
|---|---:|---|
| `position` | 1 | Uncapped labelled pixel error divided by a fixed clip scale, plus missing or falsely visible labels at one unit each, divided by placed labels |
| `temporal` | 1 | Error in adjacent hip and ankle steps in the same scale, with missing steps penalized. Without consecutive labels, a flagged proxy uses second differences of the camera-corrected hip and leg vector |
| `gaps` | 0.2 | Average missing fraction of clean pair triplets and centered speed estimates |
| `derived` | 1 | Available labelled speed and event errors scaled by reference speed, duration, frequency or size, including missed and extra events and missing measures |

The fixed scale is the clip median labelled nose-to-toe distance in pixels,
falling back to median box width. It is only an error scale. The temporal
proxy can penalize genuine motion. Check dense step errors, fast turns and
derived measurements before accepting a setting. Reports show ranking with
and without the temporal term, per-clip changes, and any holdout regression.
`out/pose-tuning/<fingerprint>/trials.json` stores all component scores and
both histories. Changing code, labels, geometry, event inputs, model, seed or
weights separates studies. Holdout labels are read after selections freeze.

## Cadence-only fallback

`summary.json` separates event cadence from `cadence.interval` and
`cadence.outages`. The latter use observed samples at their original times.
The pose signal is raw calibrated ankle depth relative to hip. The silhouette
signal uses the camera-corrected vertical centroid excluding lost, merged and
conflicting observations. The inherited 0.5–8 Hz diagnostic band is capped
below Nyquist. A detrended Lomb–Scargle scan reports span, observed fraction,
counts by quarter, longest gap, main peak, rival and harmonic ratios and
camera power. Flat signals, band-edge maxima and fewer than eight observations
cannot supply a candidate. A candidate is diagnostic. Only a validated,
supported window gets `cadence_hz`. The fallback never generates events.

To evaluate a proposed policy, manually count whole cycles between homologous
boundaries, including windows comparable to outages, and run
`uv run python -m analysis validate-cadence counts.json`. The following is
a **synthetic formatting example**. Replace every window and propose checks
from measured errors. No values in this example are installed as defaults.

```json
{
  "conditions": "front-fixed-camera",
  "policy": {
    "min_samples": 30, "min_fraction": 0.4, "min_per_quartile": 3,
    "max_gap_s": 0.6, "min_cycles": 3, "min_power": 0.4,
    "max_rival": 0.5, "max_camera_power": 0.4,
    "min_clips": 2, "max_error_hz": 0.1
  },
  "windows": [
    {"clip": "example_a", "video_sha256": "replace", "first_frame": 51, "last_frame": 231, "cycles": 6},
    {"clip": "example_b", "video_sha256": "replace", "first_frame": 76, "last_frame": 256, "cycles": 5}
  ]
}
```

Use the normalized video SHA-256 from the events file. Each source must pass
on enough distinct clips. All windows clearing its evidence checks must meet
the counted-rate error bound and be closer to the count than to half or double
that rate. Review rejected windows as well. To use an evaluated policy, set
`cadence_evidence` to the resulting JSON path relative to the settings file,
and map each applicable clip stem in `cadence_conditions` to the same conditions
string. The run rechecks the policy on the target window. Until comparable
evidence is supplied, cadence from the spectrum stays unavailable.

## Development checks on 12 December 2026

These checks use two development swims. Neither was reserved for final
assessment. The whole-clip counts below include the wall and clip edges.
Pixel errors are means on detected labelled points, before track exclusions.

| Tracked recording | Denominator | Poses | Visible pairs | Clean pairs | Hip error (measured/labelled) | Toe error (measured/labelled) |
|---|---:|---:|---:|---:|---:|---:|
| Front 01, left | 592 | 452 | 436 | 395 | 16.34 px (33/39) | 25.24 px (33/37) |
| Back 01, right | 617 | 484 | 458 | 288 | 18.44 px (33/40) | 29.08 px (31/40) |

A separate front-clip workflow check used an earlier test interval of
frames 48–592 with the already-swimming flag. **The wall and interval need
human confirmation.** Those test inputs were kept outside the ordinary clip
setup. The test used the clip's own calibration and measured 59.94 fps.
Fresh tracked inference, verified import, resume, stepping the picker, and adding
and removing a timing mark were exercised. The final imported run had 387
speed estimates in 545 frames, 317 centered, seven phases and two cycles.
Neither cycle had a supported absolute-depth lag. Simulated underwater motion
recovered the known delays −4, 0 and +4 frames at 60 fps. The real footage
does not establish lag accuracy or added explanatory value.

- The unfiltered relative trace yielded eight phases. The 0.08 and 0.14 s
  fits each gave seven. Raising visibility from 0.5 to 0.7 reduced clean pairs
  from 394 to 383. All six combinations gave two cycles. Counts alone cannot
  choose a filter.
- The 267 masking comparisons included seven sweep midpoints and nine
  reversals. The candidate bridge filled four of seven single-frame sweep gaps
  and zero of nine single-frame reversal gaps. It filled one two-frame
  reversal gap, a reason for caution. Supplying the original turn time in
  each single-frame reversal experiment recovered timing without restoring
  missing size evidence. Applying the bridge to natural gaps changed the
  phase count from seven to eight. These checks measure self-consistency.
- Both searches selected the baseline in ten trials per method with seed 0.
  The provisional temporal proxy moved scale 1.55, shift +0.08 from fifth to
  seventh in the EI–MCMC ranking. Among the candidates already tried, halving
  the position coefficient switched the selected scale to 1.30 with shifts
  +0.08 and +0.12 respectively. That sensitivity argues against promoting
  either alternative. There were no adjacent hand labels for step error and
  no dense reference for the derived term.

| Scale and shift | Visible pairs / 545 | Clean pairs / 545 | Hip error | Toe error | Cycles | Experimental loss |
|---|---:|---:|---:|---:|---:|---:|
| 1.25, 0 | 435 | 394 | 16.3 px | 25.2 px | 2 | 0.4332 |
| 1.30, +0.08 | 443 | 408 | 17.1 px | 23.8 px | 3 | 0.4496 |
| 1.30, +0.12 | 441 | 407 | 14.8 px | 29.0 px | 6 | 0.4406 |

The local development results are in `out/validation/front-development/`.
They include the test interval, four measurement files, masking comparisons,
search report, trial history and coefficient sensitivity. These outputs are
ignored by Git. Since this initial check, Back 01 has its own calibration and
wall mark. The [window comparison](window-study.md) documents the subsequent
change to the default crop. The [dense study](dense-motion-results.md)
now covers both development swims. Independent manual kick counts, a fresh
whole-clip assessment and a Windows x64 inference check remain open.
