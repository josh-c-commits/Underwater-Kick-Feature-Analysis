# Underwater Kick Feature Analysis

Measure forward hip speed, depth and dolphin kicks from side-view underwater
video. The pipeline follows one swimmer, converts image coordinates to metres
using pool markings, and detects upkicks and downkicks from ankle motion
relative to the hip. The aim is to study how cadence, amplitude and the timing
of the body wave relate to forward speed.

[Quickstart](#quickstart) · [Comparison videos](#before-and-after-videos) ·
[Outputs](#output-files) · [Dense labels](#label-and-evaluate-a-swim) ·
[Filming guide](docs/filming.md) · [Change history](CHANGELOG.md)

**Which settings should I use?** Keep the default `stable` model for measurement.
The joint Bayesian search lowered loss by 9.9% when it could tune on both
development swims. When each swim was held out in turn, mean loss rose by
12.9% relative to stable. The [results](docs/dense-motion-results.md) explain
the trade-off between position, speed and the number of usable frames.
The [decision record](docs/measurement-decisions.md) defines the measurements.

## What works on the development swims

The default for `run` with a model is **stable**, a two-pass CPU extraction
using the landmark network from MediaPipe Pose Landmarker Full. A usable frame
has a visible hip and ankle on the selected side and a clean swimmer track.
These counts exclude estimates and use the same guarded interval for each method.

| Swim | Scored frames | Single-pass tracked | Stable | Study loss, tracked → stable |
|---|---|---:|---:|---:|
| Front 01, left side | 32–459 | 344/428 (80.4%) | **360/428 (84.1%)** | 1.033 → 0.941 |
| Back 01, right side | 48–523 | 261/476 (54.8%) | **277/476 (58.2%)** | 1.333 → 1.253 |

Lower [study loss](docs/pose-experiment.md) means a better combined score for
position, interval speed and missing observations under the trial weights.
The table uses the original sparse labels. The separate [dense motion study](docs/dense-motion-results.md)
uses 2,567 positions across six landmarks, including the ankle, with a new
normalization and leave-one-swim-out checks. Its loss values use a different
reference. Both swims influenced development. Adjacent hand clicks remain
sensitive to small placement errors when converted to instantaneous speed.
**Back 01 falls short of the experimental two-thirds coverage target.** Only
281 of 476 frames passed the tracking checks, even before pose filtering.

- The [window study](docs/window-study.md) compares stabilization, body-length
  filtering and color correction. The default keeps the forward length filter.
  A backward RTS pass produced mixed results across the two swims.
- In the [mode comparison](docs/mode-study.md), MediaPipe VIDEO recovered
  324 usable frames on Front 01 and 85 on Back 01. Direct LiteRT inference
  covered every one of those frames on the same crops.
- [Automatic seeds](docs/auto-seeds.md) raised coverage from 359 to 444 of 547
  frames on an unlabeled third swim. Three manual seeds reached 467. Identity
  still needs review, so automatic seeds remain a separate experiment.
- The [optimizer and reconstruction trials](docs/pose-experiment.md#joint-reconstruction)
  compare linear, quadratic, cubic and Lomb–Scargle-assisted fits separately
  for horizontal position and depth. Estimated positions remain separate
  from measured positions.
  The [cadence-only fallback](docs/measurement-validation.md#cadence-only-fallback)
  requires matching validation evidence and cannot create kick events.

## How it works

1. **Normalize.** iPhone HDR footage is converted to standard range (roughly twice
   the floor-line contrast of a naive conversion), the frame is levelled from two
   clicks on the lane rope, and a region such as the water surface can be marked for
   later stages to ignore.
2. **Track.** A per-pixel median over the clip gives an empty-pool background plate,
   and subtracting it leaves whatever moves. You click the swimmer on any frame (a
   keyframe), and a Kalman filter follows them forwards and backwards from every
   keyframe, ruling out blobs that are the wrong size or out of reach. A frame with
   nothing plausible is reported lost rather than guessed.
3. **Stabilize** (optional). Phase correlation measures camera drift two ways: frame
   to frame (precise but drifting) and frame to background plate (noisy but
   anchored). A gated complementary filter fuses the two, and positions are
   reported in pool-fixed coordinates.
4. **Calibrate.** The refraction at the phone's flat window, which stretches the
   picture's edges underwater, is undone with one measured number per lens. Then you
   click where the pool's floor lines cross the line you swam along; one formula
   through all the clicks gives distance from the wall, and a few clicks on the lane
   rope, which floats on the surface, give depth below it. Both the ruler and surface
   are required for the measurement workflow. Mark interpolation alone cannot give depth.
5. **Estimate pose.** Rotate a pilot crop head-up. Use motion and anatomy
   checks to limit how far a jumping landmark can move the next crop. Smooth
   center and size independently, use a separate Kalman filter for projected
   body length, and reserve space for visible fingertips and toes. Apply mild
   color correction to the source frame for the second pass, then map the
   landmarks back to the original image. The source video stays unchanged.
6. **Analyze.** Save calibrated tracking positions and a swim summary. With pose,
   save hip speed and depth per frame, one row per observed upkick or downkick,
   and one row per complete down–up cycle. Without pose, individual kicks are pending.
7. **Check.** `review` steps through a tracked clip frame by frame, with a timeline
   of problem frames (lost, merged with another swimmer, or where forward and backward
   tracking disagree). Clicking the swimmer adds a keyframe and re-tracks the clip
   instantly. Overlays draw the tracked box and calibrated distance lines back onto
   the video.

[Design notes](docs/design.md) describe tracking and calibration. Each
`experiment-pose` run saves videos of selected crops with landmarks and
available hand labels under each clip's `reviews/` directory. Ordinary
measurement runs render video on request.

## Quickstart

Install [uv](https://docs.astral.sh/uv/), [FFmpeg and ffprobe](https://ffmpeg.org/download.html).
Run from the project root with the pinned Python 3.11 environment. The repository
includes example annotations and calibrations. Supply your own footage and
[Pose Landmarker Full model](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#models).
Put the model in `models/pose_landmarker_full.task` or use its existing path.
Before the first run, set the pool distances in [workflow.json](workflow.json).

```bash
uv sync --locked
uv run python -m analysis run path/to/swim.mp4 --model models/pose_landmarker_full.task --render comparison
```

For tracking and calibration alone, use `--defer-pose` in place of the model
and render flags. Later, add `--model` to resume. The examples below use
`josh_front_01` and `josh_back_01` as local clip names. Substitute yours.

Supply the clip name or the path to the raw video. On a new clip the setup session
collects two levelling points, known pool marks, points on the surface rope and a
swimmer seed as needed. The seed picker opens at frame 1: ←/→ step by frame, ↑/↓
jump in time, and **j** changes the jump in seconds. Click the swimmer on a clear
frame. Separately, press **p** on the frame the feet leave the wall, or **a** only
if the recording already starts clear of push-off. Enter saves. The new human
inputs are saved; unchanged clips do not prompt again. An existing track doesn't
need a wall mark until you want kick measurements.

**During the first conversion**, a full-resolution 4K HDR recording can take
several minutes. In a terminal, FFmpeg shows the frame count, video time and
processing speed. Video time measures progress through the recording. Let one
conversion finish before retrying that clip. The pipeline saves the finished
MP4 and then its JSON under `data/normalized/`. A leftover `.pending-*` directory
from an interrupted run is incomplete. Repeating the command reuses completed
stages. Redirected runs keep the conversion progress line quiet.

[workflow.json](workflow.json) contains the physical mark distances for the documented
pool (in metres), the surface region to ignore on new recordings, and the camera
stabilization setting. Change the physical distances before using another pool.
Saved calibration belongs to that clip's geometry. If the lens isn't recognized,
supply its measured focal length at the normalized width as `lens_focal_px`.
Set `--start-frame` / `--end-frame` once to restrict the analysis to the underwater
interval. The frame used for seeding never sets the analysis start.

### Mark the underwater interval

Review normalized clips in order, without running calibration, tracking or pose estimation.

```bash
uv run python -m analysis mark-swim josh_front_01 josh_back_01
```

On macOS you can also double-click `Mark-Swims.command` for these two clips.
Click the timeline, type a frame number and press Enter, or step with ←/→.
Use ↑/↓ for time jumps and **J** to change the jump in seconds. Scroll to zoom
and drag to pan. **S** sets the first included frame and **E** the last.
Press either key again to correct a mark. Frame numbers start at 1.

**P** separately records the feet leaving the wall. Use **A** only if the
recording starts clear of push-off. **U** clears the departure choice. You can
save boundaries before confirming wall timing. Pose measurement still requires
a departure choice and applies the configured guard after a marked push-off.

**Enter** saves this clip to `data/events/<clip>.json` and opens the next clip.
Escape or closing the window stops without saving the current clip. Previously
saved clips remain intact. Timing annotations leave tracking seeds and landmark
labels untouched. Run the command again to review or adjust existing marks.

### Extract and inspect poses

Choose the extraction method with `--pose-backend` on `run`.

| Option | When to use it |
|---|---|
| `stable` (default) | Two head-up LiteRT passes on CPU, stabilized crop, 6% reach margin and mild warming. The extra pass costs more time on first use. |
| `tracked` | Reproduce the single-pass CPU control with a 1.25× adaptive crop and original color. |
| `mediapipe` | Run the original Tasks detector and landmark graph. Some macOS builds abort during graph initialization. |

Both CPU recipes use 0.60 pose presence. Measurement uses 0.50 joint
visibility. Standalone `extract` retains its original `mediapipe` and
`tracked` modes. The two-pass recipe needs the normalized video and matching
track that `run` prepares.

```bash
uv run python -m analysis run josh_front_01 --model models/pose_landmarker_full.task --render pose-follow
```

To save a model path, set `KICK_POSE_MODEL` or add
`"model": "models/pose_landmarker_full.task"` to [workflow.json](workflow.json).
The settings path is relative to the JSON file. An existing `pose_backend`
setting still takes precedence over the default. Use `--pose-backend stable`
to override it on a run with a model.

Changing the model, track, video or extraction recipe invalidates incompatible
pose results. The first run with the new default and a configured model will
refresh older single-pass results. `--redo pose` forces both passes.
After setup, run

```bash
uv run python -m analysis run josh_front_01.mp4
```

Add `--render pose-follow` for a zoomed view with the left side in yellow and
the right side in pink, or `--render pose` for the full frame. Both videos are
optional. With no model, `run` reuses verified landmarks when available.
`--defer-pose` prevents new inference even with a configured model.

### Before and after videos

Add `--render comparison` to a run with a model or a completed pose CSV.

```bash
uv run python -m analysis run josh_front_01 --model models/pose_landmarker_full.task --render comparison
```

Open **`out/<clip>/videos/comparisons.html`** in a browser. The page labels
the two synchronized views **Before** and **After** and links the five
individual views underneath. Keep the page and its MP4s together when moving
them. The videos contain no timers, captions, tracking outlines or legends.

| File in `videos/` | What to inspect |
|---|---|
| `01-before-plain.mp4` | Full normalized frame in its original playback orientation. |
| `02-after-spotlight.mp4` | Color around the tracked swimmer, dim gray elsewhere. A lost track restores the whole frame to color. |
| `03-after-follow.mp4` | A moving close-up with fixed zoom. It uses the same crop as both annotated views. |
| `04-after-annotated.mp4` | Detected joints on the swimmer. Yellow indicates left, pink indicates right. |
| `05-after-annotated-with-interpolation.mp4` | The same detections plus green diamonds for supported hip and ankle estimates. |
| `06-before-after.mp4` | Plain footage on the left, view 05 on the right, paired by source frame. |

The follow camera can move through a tracking gap, and a visible joint can
fail a measurement check. Use the [measurement tables](#output-files) for
coverage. Each view has its own reuse record in `.cache/comparison.json`.
The original diagnostic renders remain available. For an uncalibrated
recording, [`analysis.pose_preview`](docs/window-study.md#preview-a-swim-without-labels)
accepts the same flag and writes to `<out>/videos/`.

### Trajectory reviews

Pose reviews keep the detected skeleton and draw **green diamonds marked EST**
for estimated hip or ankle positions during short, supported gaps. These markers
use linear interpolation in stabilized image coordinates. The two bounding
observations must be at most 0.25 s apart on the same uninterrupted clean
track. Estimates never count as observations for speed, coverage or kick
measurements.

In the clean comparison, green diamonds appear without text. The two annotated
views are identical if no gap qualifies. Requesting RTS separately leaves the
linear comparison unchanged.

**Joint RTS smoothing is off by default.** Add `--trajectory-rts` to `run` for
an independent offline hip and ankle trajectory export. With a pose render,
the separate `-rts.mp4` review shows green crosses on smoothed observations
and green diamonds at estimated samples. The original outputs stay available.
For footage without labels or calibration, see the
[image-coordinate preview](docs/window-study.md#preview-a-swim-without-labels).

**Moving between computers.** Copy the same normalized MP4 and its JSON, the
clip's keyframes, calibration, any `data/events` file, and the entire `out/<clip>`
directory (including `.cache`) with the project. Videos and `out/` are ignored
by Git. To bring back only the poses, copy `poses.csv` and `poses.json` together,
then use `uv run python -m analysis run josh_front_01.mp4 --poses path/to/poses.csv`.
For an older CSV without a receipt, only import it if it came from that exact video;
the importer checks the frame sequence but cannot prove its origin.

## Output files

Each run writes to `out/<clip>/`.

| File | Reading it |
|---|---|
| `boxes.csv` and `run.json` | Tracking coordinates, quality flags and stage reuse records. |
| `stable/windows.csv`, `stable/pilot/raw.npz`, `stable/mild/raw.npz` | Crop diagnostics and both unfiltered inference passes, including frame times, presence and model tensors. Each archive has a JSON receipt. |
| `poses.csv` and `poses.json` | Full-frame landmarks and a record of the video, track, model, extraction method and CSV used for reuse checks. Missing poses have blank landmarks. |
| `videos/` | `--render comparison` writes plain, spotlight, follow, annotated, annotated with interpolation and side-by-side MP4s, plus a local viewing page. |
| `pose-follow.mp4` and `annotated.mp4` | Optional close-up and full-frame pose reviews. A blank skeleton means no joints passed the visibility check for that view. |
| `joint-trajectories.csv` and optional `joint-trajectories-rts.csv` | Per-frame review coordinates, side, observed flags and separate hip and ankle sources. Calibrated runs include pool coordinates as well as full-frame pixels. |
| `kinematics.csv` | One row per frame, including elapsed time. With pose, use `hip_speed_m_s` for forward motion, `speed_quality` and its support frames for reliability, and phase/cycle IDs to join events. |
| `kick_phases.csv` | One row per upkick or downkick, including frame/time boundaries, duration, forward hip displacement, mean forward hip speed, ankle excursion and vertical ankle speed relative to the hip. `delta_v_m_s` measures change within the phase. `delta_mean_hip_speed_m_s` compares adjacent phases of the **same kind**. |
| `kicks.csv` | Each adjacent down–up pair has three turns, duration, cadence, peak-to-peak size, entry/exit speed, `delta_v_m_s`, experimental hip-to-ankle lag when supported and adjacent-cycle comparisons. |
| `summary.json` | Pose status and coverage, measured phase/cycle counts, hip speed, and separate silhouette baseline and tracking quality. `pose_status: deferred` with empty event tables means kicks have **not been measured**. |

By default the first **0.15 s after feet leave the wall** cannot contribute to
a phase. Set the clip's working threshold once with `--guard-seconds`. The detector needs
two turns *after* the cutoff and does not bridge occlusions, tracker conflicts,
or merged swimmers. Phase timing is experimental; check it on representative
footage before interpreting differences between swimmers.

The swim uses one anatomical side. Set `--side left` or `--side right` to choose it
explicitly. To reuse standing height, add a profile such as
`"swimmers": {"example": {"height_m": 1.8}}` to the settings and pass
`--swimmer example` once per clip. Without height, kick size stays available in metres.

**Optional timing review.** Use a frame from `pose_measurements.review_gaps`
in `summary.json` or start at an existing reversal to edit it.

```bash
uv run python -m analysis run josh_front_01.mp4 --review-turn 361
```

Step with the arrows, press **d** for deep or **s** for shallow and confirm with
Enter. Escape skips the edit. Backspace then Enter removes a manual mark.
Unresolved gaps never require review. This example frame is only a starting point.

**Reruns and checks.** `--redo analyze` refreshes measurements.
A seed edit reuses motion candidates; a changed ruler refreshes metrics without
retracking or rerunning pose. Older candidates without provenance are rebuilt once.
An incompatible video/reference is flagged before old clicks are reused.
The following manual checks are optional; there are no label, evaluation or
video-rendering steps in a normal run:

```bash
uv run python -m analysis review data/normalized/josh_front_01.mp4 out/josh_front_01/boxes.csv
uv run python -m analysis run josh_front_01.mp4 --render calibration follow
uv run python -m analysis --help
```

Standalone `analyze --diagnostic` allows pixel-only tracking checks; `--box-rhythm`
explicitly requests the old centroid periodogram. Neither measures individual kicks.
See [filming guidance](docs/filming.md) for setting up the camera and pool marks.

## Label and evaluate a swim

For a new recording, follow the [ankle labeling guide](docs/measurement-validation.md#dense-labels-around-reversals).
The fast picker asks for the nose and the near-side wrist, shoulder, hip, knee
and ankle. It hides predictions and saves each confirmed frame. The
[label history](data/motion-labels/README.md) explains which files to use for
the two existing swims.

| Question | Where to start |
|---|---|
| How are speed, kick phases and coverage defined? | [Measurement and validation guide](docs/measurement-validation.md) |
| Which changes are safe to use in a normal run? | [Change history](CHANGELOG.md) and [experiment status](docs/experiment-queue.md) |
| Which curve fits a short gap in each axis? | [Axis comparisons](docs/pose-experiment.md#joint-reconstruction) |
| How do we compare tracking, color, confidence, anatomy and reconstruction together? | [Dense study methods](docs/dense-motion-methods.md) and [held-out results](docs/dense-motion-results.md) |

The repository includes hand labels, example calibration and timing inputs,
and tests. Raw footage, model weights, cached predictions, local HTML reports
and generated videos stay outside Git. The [reproduction guide](docs/dense-motion-methods.md#reproduction-and-outputs)
lists what to retain from the original runs.

## Known limitations

- A pose can pass the visibility check with a foot in the wrong place. This
  happens even on some well-tracked frames of the back swim. Review the legs
  before interpreting kick timing or comparing speeds.
- When another swimmer overlaps the subject in the image, the two merge into one blob
  and the position is pulled toward the other person. Suspected merges are flagged
  and excluded from pose-based phase measurements.
- The box centre isn't the hip: it shifts with posture (arms forward in the glide,
  head and arms fading near the surface), so mean speed reads 2–5% low against
  hand-labelled hips. Tracking is weakest at the ends of a clip (push-off beside the
  wall, rising toward the surface), so review those.
- Stabilization corrects sliding, not rotation or zoom.
- Distances assume you swam above the floor line you clicked along: drifting 30 cm
  toward or away from the camera changes the scale by ~2%. A camera tilted 3° adds up
  to ~0.5% at the frame edges. Depth assumes the rope you clicked is at your lane's
  distance unless you give `--rope-offset`; swimming directly beneath it
  (`--under-rope`) makes depth exact.

## Development

```bash
uv run pytest
```

Tests cover camera geometry, tracking, crop stability, pose and cache handling,
kinematics, coverage, reconstruction, video export and the CLI. The model and
private videos are only needed to repeat the real-swim comparisons.

| Module | Role |
|---|---|
| `analysis/normalize.py` | HDR conversion, levelling, and each clip's sidecar file |
| `analysis/tracking.py` | Background plate, swimmer detection, camera stabilization |
| `analysis/association.py` | Keyframes, the Kalman search, and gap filling |
| `analysis/review.py` | The frame-by-frame review window |
| `analysis/groundtruth.py` | Hand labels and scoring tracking against them |
| `analysis/lens.py` | Undoing the underwater window's refraction; which lens shot a clip |
| `analysis/calibration.py` | Image-to-world mapping, depth below the surface, self-checks |
| `analysis/analysis.py` | Kinematics and summary metrics |
| `analysis/overlay.py` | Checking overlays and calibration stills |
| `analysis/export.py` | Spotlight and follow videos of the swimmer |
| `analysis/comparison.py` | Clean views, synchronized before/after video and per-clip viewing page |
| `analysis/label_motion.py` and `motion_picker.py` | Frame selection, fast six-point labeling, correction and resume |
| `analysis/pointpicker.py` | Zoomable click windows for seeding, calibration and labelling |
| `analysis/pose_extraction.py` | MediaPipe landmarks on square, smoothed, optionally upright crops |
| `analysis/tracked_pose.py` | CPU inference on a tracked crop using the landmark network inside a Pose Landmarker model |
| `analysis/stable_pose.py`, `stable_crop.py`, `crop_guidance.py`, `reach_filter.py` | Shared two-pass inference, crop placement and projected length |
| `analysis/joint_trajectories.py` and `rts.py` | Review-only estimates and optional backward smoothing |
| `analysis/pose_experiment.py` and `reconstruction.py` | Nested search and held-out reconstruction comparisons |
| `analysis/axis_study.py` and `axis_review.py` | Matched gap tests, hip traces and synchronized reviews |
| `analysis/tracking_trials.py`, `reliability_*.py`, `overlap_study.py` | Offline association, extra seeds and multi-person tracking checks |
| `analysis/confidence_fit.py` and `confidence_study.py` | Calibration of measurement uncertainty and experimental joint smoothing |
| `analysis/motion_*.py` | Dense study inputs, cached predictions, scoring, search, held-out replay and reports |
| `analysis/annotate.py` | Full-frame and close-up landmark overlays |
| `analysis/frames.py` | Video reading and background compositing |
| `analysis/cli.py` | Command-line interface |
| `analysis/workflow.py` and `analysis/cache.py` | Clip setup, resuming computed stages, and portable input/output fingerprints |
| `analysis/kicks.py` | Calibrated hip motion, observed up/down phases and complete cycles |
| `analysis/observations.py` | Shared coverage masks and speed support |
| `analysis/validation.py` | Label errors, gap experiments and whole-clip association checks |
| `analysis/pose_tuning.py` and `analysis/search.py` | Experimental tracked crops, EI–MCMC and maximin search |
| `analysis/cadence.py` | Window-level spectral evidence and manual count validation |
