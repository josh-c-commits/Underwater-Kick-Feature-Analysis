# Underwater Kick Feature Analysis

Measures underwater swims in metres. Classical video tracking follows the swimmer;
when MediaPipe landmarks are available, hip motion measures forward speed and
ankle motion relative to the hip identifies individual upkicks and downkicks.

The end goal is to find which features of an underwater kick, such as rate,
amplitude and body-wave phase lag, make a swimmer fast. Most of the work so far is
the measurement underneath that question: following a small swimmer through moving
caustics, lane ropes and other people, holding the camera still in software, and
turning pixels into metres through a wide lens and a flat port.

## Status

| Part | Status |
|---|---|
| Camera stabilization | Validated: ~0.4 px median error against injected, known camera drift; steady footage passes through unchanged |
| Swimmer tracking | Measured against hand labels on two clips: right swimmer on 72–84% of labelled frames from one click, mean speed 2–5% low (the box centre isn't the hip) |
| Individual kick phases and cycle distance | Implemented from observed pose landmarks; tested on simulated motion, not yet validated against manually timed swims |
| Distance and depth calibration | Lens model measured on two clips (same focal length within 0.5%); floor-line ruler and depth below the surface built, tested on exact synthetic geometry and on real floor lines; first calibration of a clip needs your clicks |
| Pose landmarks | MediaPipe Tasks and experimental tracker-guided CPU extraction from the same model. Check hip and foot placement in the close-up video. |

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
5. **Analyze.** Save calibrated tracking positions and a swim summary. With pose,
   save hip speed and depth per frame, one row per observed upkick or downkick,
   and one row per complete down–up cycle. Without pose, individual kicks are pending.
6. **Check.** `review` steps through a tracked clip frame by frame, with a timeline
   of problem frames (lost, merged with another swimmer, or where forward and backward
   tracking disagree). Clicking the swimmer adds a keyframe and re-tracks the clip
   instantly. Overlays draw the tracked box and calibrated distance lines back onto
   the video.

The reasoning behind each choice is in [docs/design.md](docs/design.md).

## Quickstart

Install [uv](https://docs.astral.sh/uv/), ffmpeg and ffprobe. Run these commands
from the project root. The project pins Python 3.11 so `uv` installs the CPU
runtime for tracker-guided poses. An older Python 3.9 environment will be
recreated on the first sync.

```bash
uv sync
uv run python -m analysis run josh_front_01.mp4 --defer-pose
```

Supply the clip name or the path to the raw video. On a new clip the setup session
collects two levelling points, known pool marks, points on the surface rope and a
swimmer seed as needed. The seed picker opens at frame 1: ←/→ step by frame, ↑/↓
jump in time, and **j** changes the jump in seconds. Click the swimmer on a clear
frame. Separately, press **p** on the frame the feet leave the wall, or **a** only
if the recording already starts clear of push-off. Enter saves. The new human
inputs are saved; unchanged clips do not prompt again. An existing track doesn't
need a wall mark until you want kick measurements.

[workflow.json](workflow.json) contains the physical mark distances for the documented
pool (in metres), the surface region to ignore on new recordings, and the camera
stabilization setting. Change the physical distances before using another pool.
Saved calibration belongs to that clip's geometry. If the lens isn't recognized,
supply its measured focal length at the normalized width as `lens_focal_px`.
Set `--start-frame` / `--end-frame` once to restrict the analysis to the underwater
interval. The frame used for seeding never sets the analysis start.

### Extract and inspect poses

Place the MediaPipe Pose Landmarker Full model at `models/pose_landmarker_full.task`
or pass the path to your existing file. This command works from the start of a
new clip or resumes a previous run.

```bash
uv run python -m analysis run josh_front_01.mp4 --model models/pose_landmarker_full.task --pose-backend tracked --render pose-follow
```

The experimental `tracked` option runs the landmark model directly on the
tracked swimmer using LiteRT on the CPU. It avoids starting the MediaPipe
Tasks graph, which can crash on some Macs. The default `mediapipe` option
uses the original person detector and landmark model. Changing the method,
model, video or tracking results triggers fresh extraction.

To make this a one-command workflow, add `"model": "models/pose_landmarker_full.task"`
and `"pose_backend": "tracked"` to the existing [workflow.json](workflow.json).
The model path is relative to that file. You can also override the path with
`KICK_POSE_MODEL` or `--model`. After setup, run

```bash
uv run python -m analysis run josh_front_01.mp4
```

Add `--render pose-follow` for a zoomed view with the left side in yellow and
the right side in pink, or `--render pose` for the full frame. Both videos are
optional. With no model, `run` reuses verified landmarks when available.
`--defer-pose` prevents new inference even with a configured model.

**Moving between computers.** Copy the same normalized MP4 and its JSON, the
clip's keyframes, calibration, any `data/events` file, and the entire `out/<clip>`
directory (including `.cache`) with the project. Videos and `out/` are ignored
by Git. To bring back only the poses, copy `poses.csv` and `poses.json` together,
then use `uv run python -m analysis run josh_front_01.mp4 --poses path/to/poses.csv`.
For an older CSV without a receipt, only import it if it came from that exact video;
the importer checks the frame sequence but cannot prove its origin.

**Files in `out/<clip>/`:**

| File | Reading it |
|---|---|
| `poses.csv` and `poses.json` | Full-frame landmarks and a record of the video, track, model, extraction method and CSV used for reuse checks. Missing poses have blank landmarks. |
| `pose-follow.mp4` and `annotated.mp4` | Optional close-up and full-frame pose reviews. A blank skeleton means no joints passed the visibility check for that view. |
| `kinematics.csv` | Calibrated track per frame. With pose, `hip_x_m`, `hip_depth_m`, `hip_speed_m_s` and ankle depth relative to the hip. Missing observations stay blank. |
| `kick_phases.csv` | One row per upkick or downkick, including frame/time boundaries, duration, forward hip displacement, mean forward hip speed, ankle excursion and vertical ankle speed relative to the hip. Deltas compare consecutive observed phases of the **same kind**. |
| `kicks.csv` | One row per uninterrupted down–up pair: phase IDs, duration, cadence, hip displacement, mean forward speed and changes from the preceding adjacent cycle. |
| `summary.json` | Pose status and coverage, measured phase/cycle counts, hip speed, and separate silhouette baseline and tracking quality. `pose_status: deferred` with empty event tables means kicks have **not been measured**. |

By default the first **0.15 s after feet leave the wall** cannot contribute to
a phase. Set the clip's working threshold once with `--guard-seconds`. The detector needs
two turns *after* the cutoff and does not bridge occlusions, tracker conflicts,
or merged swimmers. Phase timing is experimental; check it on representative
footage before interpreting differences between swimmers.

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

Tests cover normalization, tracking, stabilization, the lens model and
calibration, kinematics, ground-truth scoring, video export, pose-extraction
cropping and the command-line interface.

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
| `analysis/pointpicker.py` | Zoomable click windows for seeding, calibration and labelling |
| `analysis/pose_extraction.py` | MediaPipe landmarks on square, smoothed, optionally upright crops |
| `analysis/tracked_pose.py` | CPU inference on a tracked crop using the landmark network inside a Pose Landmarker model |
| `analysis/annotate.py` | Full-frame and close-up landmark overlays |
| `analysis/frames.py` | Video reading and background compositing |
| `analysis/cli.py` | Command-line interface |
| `analysis/workflow.py` and `analysis/cache.py` | Clip setup, resuming computed stages, and portable input/output fingerprints |
| `analysis/kicks.py` | Calibrated hip motion, observed up/down phases and complete cycles |
