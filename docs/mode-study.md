# Does MediaPipe video tracking help underwater?

**Keep the direct LiteRT landmark pass for these crops.** On the two labeled swims, every usable hip-and-ankle observation from MediaPipe VIDEO was already covered by LiteRT. On the third swim, VIDEO added one such frame (453) and missed 153 that LiteRT covered. The stabilized LiteRT recipe is now the default for `run` with a model. Tracking, scoring and fallback rules are unchanged.

## What the comparison measures

The three inputs were the saved, stabilized crops with a forward body-length filter, 6% margin and mild full-frame warming. The recorded swimmer identity, crop coordinates, Full model, head-up orientation and timestamps were fixed for each clip. The experiment tests pose estimation given these windows. They were originally guided by a LiteRT pilot, so this is a comparison inside the current pipeline. An independent detector starting from uncropped footage could behave differently.

- **LiteRT** runs the landmark network directly for each crop. The model, runtime, transforms, timestamps, source and geometry were checked against its cached unfiltered outputs. Its original scores reproduced on both labeled swims.
- **IMAGE** runs the MediaPipe Tasks detector and landmark pipeline independently for each frame.
- **VIDEO** uses a separate stateful Tasks graph for each clip, in chronological order with presentation times rounded to milliseconds. Every available crop goes through the graph, including frames outside the evaluation interval. This comparison includes all mode-specific processing. It cannot separate the effects of tracking, internal cropping and smoothing.

The main comparison requests one pose per crop. Both Tasks modes use the CPU, 0.40 detection, 0.60 presence and 0.60 tracking thresholds. The joint visibility cutoff is 0.50 throughout. The supplementary two-pose comparison matches the original cropped Tasks workflow, selecting the returned person nearest the tracked swimmer. The model file SHA-256 is `4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad`.

## Availability

The front swim uses the left side and frames 32–459. Back 01 uses the right side and frames 48–523. These are the manually marked intervals with the existing wall guard. Back 02 uses all 547 frames, right side and the same frozen track with seeds 145 and 401 across all methods. Back 02 lacks calibration and manual landmarks, so its comparison covers availability and motion only.

A pose is any returned detection. A visible pair requires both joints on the fixed side inside the frame and above threshold. Usable pairs also require a clean track. The last two columns count missing runs of usable pairs and their longest duration, including boundary gaps. No interpolation or joint RTS was used.

| Swim | Method | Poses | Visible pairs | Usable pairs | Coverage | Gaps | Longest gap |
|---|---|---:|---:|---:|---:|---:|---:|
| Front 01 | LiteRT | 417 | 404 | 360/428 | 84.1% | 13 | 0.384 s |
| | IMAGE | 226 | 203 | 199/428 | 46.5% | 24 | 1.552 s |
| | VIDEO | 335 | 335 | 324/428 | 75.7% | 7 | 1.552 s |
| Back 01 | LiteRT | 471 | 468 | 277/476 | 58.2% | 24 | 0.534 s |
| | IMAGE | 75 | 3 | 1/476 | 0.2% | 2 | 4.738 s |
| | VIDEO | 304 | 171 | 85/476 | 17.9% | 8 | 4.972 s |
| Back 02 | LiteRT | 490 | 488 | 444/547 | 81.2% | 7 | 0.734 s |
| | IMAGE | 79 | 23 | 23/547 | 4.2% | 16 | 2.936 s |
| | VIDEO | 329 | 292 | 292/547 | 53.4% | 2 | 3.070 s |

The study writes the coverage plot to `out/pose-experiments/mode-tests/coverage.png` locally.

On Front 01 both Tasks modes missed frames 32–124. VIDEO then returned a pose for every remaining eligible frame. This explains how it could have fewer interruptions than LiteRT yet still miss more of the swim. On Back 01 the upstream track alone limited usable coverage to 281/476 (59.0%), below the two-thirds minimum of 318 frames. LiteRT captured 277 of those 281 opportunities. Only LiteRT and VIDEO on Front 01, and LiteRT on Back 02, reached two-thirds.

## Accuracy on the same observations

These paired comparisons use only positions, speed intervals and three-frame sequences that **both** LiteRT and VIDEO supported. A position is one clicked nose, hip or toe at a labeled timestamp. Position RMSE uses the calibrated horizontal and depth coordinates. Speed RMSE uses mean horizontal hip speed between successive clicks with continuous support between them. Sparse labels cannot establish instantaneous speed accuracy.

| Swim | Common metric | Count | LiteRT | VIDEO |
|---|---|---:|---:|---:|
| Front 01 | Position RMSE | 66 | 6.58 cm | 6.94 cm |
| | Speed RMSE | 20 | 0.0659 m/s | 0.0725 m/s |
| | Jitter proxy | 314 | 6.31 px | 7.38 px |
| Back 01 | Position RMSE | 27 | 8.27 cm | 70.16 cm |
| | Speed RMSE | 3 | 0.0938 m/s | 0.1315 m/s |
| | Jitter proxy | 72 | 7.46 px | 7.29 px |
| Back 02 | Jitter proxy | 287 | 6.29 px | 6.75 px |

The existing jitter proxy averages the magnitude of the second difference of the camera-corrected hip position and the ankle-minus-hip vector. It includes genuine kick motion. Changing which frames enter the average can reverse the result. For example, comparing all available front triplets would put LiteRT at 9.13 px and VIDEO at 7.38 px. Matching the 314 shared triplets puts LiteRT lower.

On the 46 positions and nine speed intervals all three modes shared on Front 01, LiteRT, IMAGE and VIDEO yielded 6.58, 17.67 and 6.80 cm position RMSE and 0.0775, 0.0974 and 0.0706 m/s speed RMSE. Back 01 had just three common positions and no common speed intervals across all three. IMAGE had no usable three-frame sequence on Back 01. The study saves paired comparisons and counts locally in `out/pose-experiments/mode-tests/matched.csv`.

## Scoring the whole interval

The observed error columns report supported targets only, with counts. Missing positions and intervals still enter the existing direct objective at the frozen missing cost. It uses equal-weight normalized RMS error plus the nearest-observation gap penalty, with the earlier study's provisional weight 1 and time scale 0.5 s. A missing interval is never assigned an observed speed. Loss values below minimum coverage remain diagnostic. A large error can exceed the finite missing cost.

| Swim | Method | Position RMSE (support) | Speed RMSE (support) | Normalized error | Gap penalty | Loss |
|---|---|---:|---:|---:|---:|---:|
| Front 01 | LiteRT | 6.85 cm (71/90) | 0.0659 m/s (20/29) | 0.917 | 0.024 | 0.941 |
| | IMAGE | 17.67 cm (46/90) | 0.0974 m/s (9/29) | 1.488 | 0.421 | 1.909 |
| | VIDEO | 6.94 cm (66/90) | 0.0725 m/s (20/29) | 0.959 | 0.342 | 1.301 |
| Back 01 | LiteRT | 8.90 cm (57/93) | 0.0747 m/s (8/30) | 1.185 | 0.068 | 1.253 |
| | IMAGE | 125.32 cm (5/93) | Unavailable (0/30) | 2.650 | 4.122 | 6.772 |
| | VIDEO | 70.16 cm (27/93) | 0.1315 m/s (3/30) | 3.202 | 3.195 | 6.397 |

The optional two-pose setting yielded 201, 1 and 27 usable IMAGE pairs and 236, 90 and 85 usable VIDEO pairs respectively. It offered little benefit on Back 01 and substantially reduced VIDEO coverage on the other two swims. The project settings are unchanged.

## Visual checks

Each comparison shows a wider original view with the crop outlined, LiteRT, IMAGE and VIDEO in reading order. The lower panels use the same crop as LiteRT. The skeleton is projected back to horizontal swimming orientation. Yellow marks the left side and pink the right. White rings are hand labels. The videos retain predictions on excluded frames for review. The label-only videos show one labeled frame per second, sampled from the original sequential inference.

The review videos are local outputs. Each `out/pose-experiments/mode-tests/<clip>/`
directory contains `comparison.mp4`, `two-pose.mp4` and, for the two labeled
clips, `labeled-frames.mp4`.

- At Front 01 frame 421, IMAGE puts the nose near the legs. VIDEO stays close to the labeled nose.
- At Back 01 frame 121, VIDEO places the hip about 1.03 m from the label. At frame 136, its nose prediction is above the crop and about 2.55 m from the label. The point falls outside the displayed square. Thirty VIDEO nose predictions on clean eligible frames cleared visibility and full-frame bounds while falling outside the model crop. The study reports those flags separately and keeps the original scoring rule.
- At Back 01 frame 346, VIDEO follows the foreground swimmer while IMAGE returns no pose.
- At Back 02 frame 453, VIDEO returns the only usable pair that LiteRT missed across the three runs. Its accuracy cannot be confirmed without a click.

## Reproduce

The pinned MediaPipe 1.0.1 Tasks graph aborted during Metal initialization on the Mac even with the CPU delegate. Both Tasks modes used the same isolated MediaPipe 1.4.0 package with the existing environment's dependencies. The original project environment and lock file remain intact. These results apply to the tested runtime. From the project root, the following commands use the existing cached experiments.

```bash
mp_dir=$(mktemp -d)
uv pip install --python .venv/bin/python --target "$mp_dir" --no-deps mediapipe==1.4.0
study=out/pose-experiments/studies/5017a3ea5a05429f06d8/budget-14
preview=out/pose-experiments/unlabeled/josh_back_02
for stage in mode_inference mode_study mode_review
do
  PYTHONPATH="$mp_dir:." .venv/bin/python -m "analysis.$stage" \
    josh_front_01 josh_back_01 josh_back_02 --study "$study" \
    --preview "$preview" --model "$HOME/Downloads/pose_landmarker_full.task" || break
done
```

`overview.csv` and `dropouts.csv` are in `out/pose-experiments/mode-tests/`. Each clip has one row per frame in `availability.csv`. Each Tasks arm preserves every returned pose and world landmark in `raw.npz` before person selection or external visibility filtering. The internal graph can reject poses before returning them. The recipe preserves the chosen indices and the LiteRT control hash. Calibrated arms include the per-target positions and interval speeds with unsupported values flagged. The recording and assessment rules are unchanged.
