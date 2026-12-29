# Comparing swimmer crop windows

This experiment replays a guided `experiment-pose` study. Run from the project root with the same settings, calibrated clips, hand labels, events and tracked Full model. The earlier [pose study](pose-experiment.md) describes those inputs. In the comparisons below, **production** means the original single-pass `tracked` control. The current `run` default, `stable`, uses the forward length filter with mild warming at 0.60 presence. Tracking, measurement definitions and the cadence fallback are unchanged.

```bash
study=out/pose-experiments/studies/5017a3ea5a05429f06d8/budget-14
model=models/pose_landmarker_full.task
for clip in josh_front_01 josh_back_01
do
  uv run python -m analysis.window_study "$clip" --study "$study" --model "$model" --stage stable
done
```

Use the budget directory from your own run if replaying another study. The runner verifies the normalized video, tracking, annotation, calibration, previous predictions, model and runtime. It reads the frozen production and direct-winner arrays. These are local outputs, so they must be present in the checkout.

## Crop design

The production pilot supplies all 33 landmarks. No label or later trial steers the window. The earlier motion and anatomy checks limit which wrist, foot and torso predictions can move the center. The arm and foot independently vote on where the body midpoint lies. Each vote is weighted by pose presence and joint visibility. The torso gets double weight. A weaker vote follows the original smoothed track. The pilot side with the most complete poses guides the box while the scoring side stays fixed.

The planner estimates reach from the 85th percentile of trusted fingertip-to-toe distances in a centered one-second window. It also reserves room beyond a folded wrist. The baseline interpolates through missing scale measurements. Gaussian smoothing uses separate widths of 0.16 s for center and 0.38 s for size. Both use nearby future frames. These are retrospective estimates.

| Run | Purpose |
|---|---|
| production | Standard 1.25 crop and thresholds of 0.60 and 0.50 |
| previous | Prior guided direct winner, with its own frozen confidence cutoffs |
| centre | Blend and smooth the center, keeping previous crop widths |
| size | Smooth the earlier widths independently as well |
| stable | Require coverage of all confident, in-frame pilot landmarks including finger and toe tips, with 10% extra reach on each side |
| compact | Reduce the base margin to 6% on each side |
| guarded | Add a forward extension of 34% of reach from the pilot nose to the compact bounds |
| protected | Add up to 10% of reach per side during track failures to the compact bounds |

All four constrained variants include up to 8% extra reach per side for uncertain endpoints, smoothed in time. The square fits both axes. The planner grows in advance of an expansion, limiting changes in log width to 0.65 per second before pixel rounding. The original frame caps the size and limits the center. Lost frames with no original crop stay unavailable. Each windows.csv records the bounds, estimates and any pilot points missed. A guard can only cover visible evidence and estimated extensions. A position outside the actual source video is unknowable.

## Reading the output

See `window-tests/<clip>/` under the budget directory. `overview.csv` includes detection counts, track-qualified coverage, gap metrics, label containment, RMSE and loss. `matched.csv` compares each pair on their common supported labels and speed intervals. `thresholds.csv` checks threshold sensitivity without repeating inference. The production baseline also appears at the same thresholds as the experiment there.

Each new setting saves a review video with source frame number, landmark predictions and manual labels, a raw tensor archive, its receipt, and full time-aligned trajectory and speed tables. White rings are clicked points, grey outlines are filtered predictions. A colored skeleton may still be excluded from measurement by tracking quality. Review clips show both panels at the same frame number. Green EST markers identify individual linear gap estimates for visual review. They never complete the measured skeleton.

The loss uses the production normalization and missing costs of the input study with the original linear gap convention. Estimated positions and reconstructed samples earn no coverage credit. All comparisons here use the direct estimator. Count only observed hip and ankle pairs on eligible clean tracks for the two-thirds requirement. The experimental cutoffs and smoothing widths have been checked on development clips only.

## Independent length filter

Set `--stage kalman` to compare the compact windows with two offline length variants. The additional filter estimates projected extension in pixels and its change per second at the recorded timestamps. The original position Kalman filter stays separate and unchanged. The size estimate uses the baseline before the first reliable length, then predicts through missing or suspect observations. The rate decays with a 0.6 s time constant. Measurement noise is 4% of projected reach. The acceleration coefficient is 0.14 times reach and the update gate is four innovation standard deviations. These parameters are exploratory.

`kalman` feeds the length estimate to the same center and width planner as compact. `kalman_pad` also adds up to 10% per edge when measurements disappear. A predicted length never becomes a measured hip or ankle. The forward pass uses an offline preprocessed signal and centered crop smoothing, so the complete estimator requires recorded footage.

`length-mask.csv` compares recovery of the model-derived reach proxy for 0.10, 0.25 and 0.50 s artificial gaps. Each gap is removed before recomputing the local extension statistic on eligible pilot spans. The comparison is between two-sided interpolation and the forward filter. The pilot positions and trust flags stay fixed. These tests measure proxy repeatability. They cannot establish true anatomical length.

## Full-frame color trials

Run the same command with `--stage color` after reviewing the filter results. It includes the previous stages and reuses their verified raw predictions and reviews. The unmodified `kalman` windows serve as the control for every color trial. The runner changes **every pixel of the decoded frame** before extracting the square and turning it head-up. The original recording, pilot, tracking decisions, model, anatomical side and confidence settings stay fixed. Color cannot rescue a frame the tracker excluded from measurement.

The transforms are constant across clips, time and location. The original underwater recordings have a strong blue cast and little red detail on the swimmer. The warm mixes use the green and blue channels to approximate that missing information. There is no matching dry-land color reference.

| Run | Change to the network input |
|---|---|
| mild | Halfway between the original and warm transforms |
| warm | Stretch blue and green contrast and estimate red from their difference and the weak original red |
| rose | An alternative red estimate with more weight on the original red |
| warm_contrast | Apply warm and increase contrast by 55% around level 160 |
| contrast | Apply the same contrast increase to the original |
| gray | Apply standard grayscale weights to all three output channels |

`analysis/color_trials.py` defines the matrices. Each `raw.json` stores the matrix in blue, green, red, constant order. Results saturate to the 8-bit channel range once. Each color review shows the unchanged crop on the left and the corrected crop on the right, with independent raw predictions on each side. Compare pose and joint counts, correctly tracked pairs, supported errors and missing-cost-adjusted loss separately. A pose on the wrong swimmer can pass a confidence threshold.

The initial six color trials use the direct winner's frozen thresholds. `thresholds.csv` includes a separate sensitivity check. The `production-cutoffs` subdirectory compares mild warming and unmodified color at the production thresholds using those same raw tensors. We chose this follow-up after inspecting the sensitivity results. It keeps its own video, paired errors, unsupported targets, and raw file references. The comparison commands never change the settings used by ordinary runs.

`compact_mild` reuses the same mild transform with interpolated length on the compact crop. Its video in the main comparison holds length estimation fixed and changes color. The video in `production-cutoffs/compact_mild/` holds color and both thresholds fixed, with filtered length on the left and interpolation on the right.

## Preliminary results on the two development swims

The previous guided direct winner and all new variants used the same guarded frames, 32–459 on the front and 48–523 on the back. The experimental rows below use 0.30 presence and 0.50 visibility except where specified. Production uses 0.60 and 0.50. The table counts observed same-side hip and ankle pairs after track checks. Lower loss is better.

| Setting | Front pairs / 428 | Front loss | Back pairs / 476 | Back loss |
|---|---:|---:|---:|---:|
| Production | 344 | 1.033 | 261 | 1.333 |
| Two-parameter control | 344 | 1.021 | 269 | 1.426 |
| Previous guided winner | 355 | 0.942 | 228 | 1.409 |
| Compact | 362 | 1.045 | 272 | 1.359 |
| Independent length filter | 362 | 1.015 | 274 | 1.355 |
| Length filter with mild warming | 362 | 1.443 | 278 | 1.253 |
| Length filter at 0.60 | 356 | 1.032 | 270 | 1.356 |
| Length filter with mild warming at 0.60 | 360 | 0.941 | 277 | 1.253 |
| Compact with mild warming at 0.60 | 361 | 1.145 | 277 | 1.256 |

The compact crop eliminated the previous 86 center jumps over 20 pixels and 48 width changes over 10% across both eligible intervals. It covered all 183 manual nose, hip and toe points. No fingertip ground truth was available. The length filter reduced combined loss slightly at the original cutoffs, but two-sided interpolation recovered artificially hidden reach estimates better at all three durations.

Mild warming at 0.60 improved both swims compared with unchanged color at the same thresholds on the same filtered windows. Front frame 43 shows why the apparent advantage needs replication. Changing width from 911 to 914 pixels with a one-pixel shift on both axes changed pose confidence from 0.636 to 0.422. Both predictions missed the toe by about 76 cm. The filtered version rejected the observation and cannot measure the 43–57 speed interval. The back swim has only 281 clean tracks, below the two-thirds requirement of 318. Both clips influenced development. The default is a development choice. A new labeled swim is still needed to assess generalization.

## Backward smoothing and hybrid reconstruction

To compare the saved forward length filter against a Rauch–Tung–Striebel (RTS) pass on the same inputs, run these after the color study. The commands use the `study` and `model` variables set above.

```bash
for clip in josh_front_01 josh_back_01
do
  uv run python -m analysis.rts_study "$clip" --study "$study" --model "$model"
  uv run python -m analysis.hybrid_study "$clip" --study "$study"
done
```

The first command requires the exact cached Kalman controls from the color study. The backward pass stores each forward transition, prediction and filtered state with their covariances. It uses the actual elapsed times, the same accepted updates, rate limits and noise settings, and the final forward state as its endpoint. The existing forward gate and scale-dependent noise remain fixed during the backward pass. Before initialization the planner still uses its prior. The later, centered crop smoothing can affect earlier windows. This test needs the recorded sequence.

The smoother acts on projected body length and its rate. The position tracker, landmark measurements and production estimator stay unchanged. The unmodified and padded comparisons use the frozen direct winner’s cutoffs. For padded windows, both sides retain the same forward uncertainty reserve. The warmed comparison uses the production cutoffs. Each side-by-side video shows forward on the left and RTS on the right. The `mild` video label on the left means forward with mild warming.

See `rts-tests/<clip>/` under the budget directory. `overview.csv` holds the direct scores and `matched.csv` compares shared targets. `thresholds.csv` checks sensitivity. `length-mask.csv` retains the same artificial gaps and reach proxy as the earlier study. `rts/windows.csv` is also the geometry used for `rts_mild`. The receipt points to all raw tensors.

The second command independently scores the two warmed prediction sets using direct measurement, linear interpolation, Lomb–Scargle-assisted reconstruction, and a hybrid. The hybrid takes horizontal position from linear interpolation and depth from the spectral fit. It requires support for both coordinates and gives no observation credit for filled gaps. `reconstruction.csv` holds the resulting scores and the `reconstruction/` subdirectory distinguishes measured, reconstructed and unsupported samples. `hidden-hips.csv` tests 1, 5 and 11 hidden frames around one observed hip label at a time. The study masks all pose coordinates before estimating frequency and smoothing. Compare the same supported center labels at each block length. The artificial tests keep tracking and crop inputs fixed.

## Preview a swim without labels

This separate command uses a normalized video and matching track. It requires no ground-truth CSV, wall timing or calibration. The example reproduces the visual review of `josh_back_02`. The frame and pixel coordinates identify the foreground swimmer for tracking. Select appropriate seeds for other clips. For the regular measurement workflow, keep using `analysis run` with the recording's own calibration and timing.

```bash
d=out/pose-experiments/unlabeled/josh_back_02
mkdir -p "$d/review"
uv run python -m analysis normalize-video data/raw/josh_back_02.mov "$d/josh_back_02.mp4" --ignore-top .33
uv run python -m analysis track "$d/josh_back_02.mp4" "$d/review/boxes.csv" --stabilize \
  --keyframes "$d/review/seed.json" --seed-at 145 2680 1168 --seed-at 380 1684 1132 --seed-at 430 1488 1107
uv run python -m analysis.pose_preview "$d/josh_back_02.mp4" "$d/review/boxes.csv" \
  --model models/pose_landmarker_full.task --out "$d/review" --render comparison
```

The optional `--render comparison` also saves the [clean comparison videos](../README.md#before-and-after-videos)
in `$d/review/videos/`. Open `comparisons.html` there. This example follows
the three manual seeds above. The [automatic seed experiment](auto-seeds.md)
starts from the single click at frame 145, so the two follow views can differ.

The whole clip is for visual inspection. Counts include entry and surfacing. No underwater interval or physical performance is inferred. The preview uses the head-up tracked model, forward length filter, stabilized 6% crop, mild warming and 0.60/0.50 cutoffs. One side is selected for the entire video from clean, visible pairs unless you supply `--side`. The wider panel shows the source image and outlines the exact model crop. The other panel shows the corrected model input before rotation, with accepted landmarks and filtered raw points. The two raw passes are kept in `pilot/raw.npz` and `mild/raw.npz`. The per-frame coordinates and sources are in `joint-trajectories.csv`.

### Joint trajectories

Both the preview and `analysis run` accept `--trajectory-rts`. Leave it out for direct observations and visual-only linear gap estimates. In either mode each joint is handled independently. The trajectory stops at untracked, merged, conflicting or out-of-interval frames. Missing positions require clean observations on both sides no more than 0.25 seconds apart. The rule uses presentation timestamps. No extrapolation occurs. A rejected model pose can have a supported estimate derived from neighboring frames.

The opt-in RTS model works on camera-stabilized image coordinates using a constant-velocity state per axis and independent noise settings for hip and ankle. The forward pass updates only on observations. The backward pass can use later evidence within each supported span. Timings and coefficients are experimental. In particular the ankle model allows faster vertical motion. Coordinates receive the frame's camera offset again for drawing. If a calibration is available in `run`, the separate review table also projects the stabilized positions to distance and depth. The sources are `observed`, `linear`, `smoothed`, `rts_gap` or `unsupported`. The original observation flags remain separate and no estimate enters the production measurement tables.
