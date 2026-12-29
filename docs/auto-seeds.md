# Automatic tracking seeds

This offline experiment starts with a swimmer selected by hand. It reuses motion
candidates, tests extra seeds, and writes a separate track and a pose review.
It leaves the normal run, manual marks, wall timing, gap policy and measurements
unchanged. The existing track command's `--auto-seed` option still means
"start on the largest object" and is unrelated to this experiment.

## Reproduce the one-click comparison on josh_back_02

Run from the project root on the Mac with the original one-seed track, cached
candidates and mild preview. The folder `review/` contains later manual
corrections. Keep those out of the input. The one-seed pass starts at frame 145.
The experiment checks the saved video, model, track and raw prediction fingerprints
and replays the marks to confirm that they reproduce the input boxes.

```bash
d=out/pose-experiments/unlabeled/josh_back_02
uv run python -m analysis.seed_study "$d/josh_back_02.mp4" "$d/boxes.csv" \
    --keyframes "$d/seed.json" --model "$HOME/Downloads/pose_landmarker_full.task" \
    --side right --preview "$d" --out "$d/auto-seeds"
```

The `--preview` option uses the local `analysis.pose_cache` and
`analysis.pose_preview` modules. It takes the frozen, unsmoothed mild pass as
input and uses the same preview recipe with joint RTS off for the output.
For other recordings, use the matching normalized video and original track
with its sibling `*_candidates.csv`. Omit `--preview` to run a self-contained
comparison with the tracked backend's direct head-up 1.25× crops on both sides.
This direct mode caches all 33 landmarks and presence scores before selection.
It requires the Full pose model, LiteRT, ffmpeg and ffprobe.

## Inspect the result

- `preview.mp4` shows the swimmer crop and pose landmarks. Inspect recovered
  stretches and adjacent swimmers, especially where they overlap.
- `boxes.csv` uses one row per original frame. A machine seed has
  `automatic_seed=True` and `source=detected`. Only a human selection has
  `source=keyframe`. The manual JSON is never rewritten.
- `seeds.json` records proposed positions, the adjacent gap, acceptance or
  rejection, thresholds, input hashes, and counts of clean frames gained and
  lost. Screening counts are per gap edge, so one frame can be considered twice.
  The observed hip/ankle counts use the same side for the whole clip. They
  exclude estimates, merges and conflicts. Coverage alone cannot validate identity,
  positional accuracy, or speed.

## Selection and validation

All thresholds are provisional. For a run of at least two missing, merged or
conflicting frames, search up to 0.55 s on each side among consecutive clean
observations. Consider only full wrist-to-toe chains on the chosen side, in
anatomical order, inside the image and model crop. Require pose presence of
0.90 and all six visibility scores of at least 0.75. Use `--presence` and
`--visibility` to vary only seed selection. Save separate output folders for
different trials.

Fit the recent centroid path in camera-corrected pixels using actual timestamps
and up to 0.35 s of uninterrupted history toward the nearest manual seed. The
test frame stays out of that fit. Require one matching foreground component
within 0.15 local body lengths of the prediction. Check its span, bounds, height
and centroid against the pose and recent silhouette widths. Keep the best motion
match per edge, spacing seeds by at least 0.5 s. An absence mark separates
independent sections. No proposal comes from an estimated position, a hand
label, or a post-recovery prediction.

Test each proposed seed with the original bidirectional Kalman association,
longest gap first. Keep a seed only if clean coverage increases both locally
and overall. Reject new conflicts, lost detections, large position changes,
and abrupt jumps or reversals in recovered stretches. Changes to the rolling
merge flags can still move clean coverage between frames. Inspect both gains
and losses. If no seed qualifies, keep the original track.

For the saved back clip, compare with the one-click run (369 clean frames,
359 observed right hip/ankle pairs out of 547) and the separate three-click
review (508 clean frames, 467 pairs). These are prior controls. They contain
no ground-truth coordinates. Review the last 129 frames carefully. The initial
track has no crop from frame 419, so a seed has to come from a supported frame
before that loss. Repeat with other swims and held-out labels before enabling
any default change.

## Preliminary results on josh_back_02

The comparison covers all 547 frames, including entry and surfacing. Each
run used the same recording, model, right side, mild color correction, forward
body-length filter, and 0.60/0.50 pose and landmark cutoffs. Hip and ankle RTS
remained off. The two automatic runs each started from frame 145 alone.

| Seed frames | Clean track | Observed right hip and ankle | Pair coverage |
|---|---:|---:|---:|
| Manual 145 | 369 | 359 | 65.6% |
| Manual 145, automatic 401 | 482 | 444 | 81.2% |
| Manual 145, automatic 347 at stricter visibility | 470 | 443 | 81.0% |
| Manual 145, 380, 430 | 508 | 467 | 85.4% |

The frame 401 proposal cleared the six landmark checks with minimum visibility
0.845 and pose presence 0.999. Its centroid was 0.0036 local body lengths from
the position predicted by recent motion. Replaying from this frame recovered
the earlier gap at 379–393 and 70 observed pairs at 419–503. Over the full clip
the method gained 91 observed pairs and lost six (49 and 117–121). Five of
those losses came from changed merge flags. Frames 66 and 358 gave no further
gain and were rejected.

The same frozen pilot was screened at all nine combinations of presence
0.80, 0.90 and 0.95 with visibility 0.60, 0.75 and 0.90. Only the visibility
cutoff changed the extra seed. The lower two cutoffs selected 401 and 0.90
selected 347. Both unique tracks were evaluated with fresh pose inference.
Reproduce the stricter run using `--visibility 0.90` and a separate output
folder such as `"$d/auto-seeds-strict"`.

At frames 504–535 the frame 401 track required an individual component of
at least 3,957 pixels. The largest component in the swimmer's vicinity
(centroid x between 900 and 1,730, y between 950 and 1,210) had only 3,945.
The size check occurs before fragments can be rejoined. The bounded crop
still let the pose model find a visible right hip and ankle on 29 of these 32
frames. All 29 were excluded by the existing track quality rule. The later
manual seed at 430 set a lower area cutoff of about 2,471 pixels and the
three-click run retained 25 observed pairs in that stretch. The vicinity
above is a diagnostic for this clip only. No measurement cutoff changed.

The saved experiment includes `auto-seeds/comparison.csv` (per-frame flags),
`thresholds.csv` (seed search), `comparison.mp4` (synchronized comparison)
and `recovery-slow.mp4` (frames 361–547 at quarter speed). The 2×2 comparison
shows a central 16:9 strip across each model crop with all accepted landmarks
in view. Use `preview.mp4` for the full square crop and the filtered points.

## Later tracking checks on Back 02

Each comparison below covers all 547 frames of the same uncalibrated clip.
The automatic variants start from the same manual click at frame 145.

| Track | Observed hip and ankle pairs |
|---|---:|
| Original manual seed only | 359 |
| Gap-triggered extra seed at frame 401 | 444 |
| Uncertainty-triggered seeds at the 2% threshold | 445 |
| Adaptive silhouette area alone | 447 |
| Three manual seeds at frames 145, 380 and 430 | 467 |

These are separate replays. Pair counts measure availability and cannot
confirm identity or position accuracy. See the [tracking experiment](dense-motion-methods.md#tracking-experiment)
for the uncertainty calculation and straight-swimmer area update.
