# What transferred between the two swims?

**Keep the stable two-pass extractor.** Joint Bayesian optimization reduced
development loss by 9.9% relative to stable when both swims supplied labels.
When trained on the other swim only, it scored worse than stable on each swim.
Mean held loss rose by 12.9%. The simpler two-parameter control narrowly
won the average, but it covered fewer frames and its gains were concentrated
on Front.

These are development recordings of one swimmer, with one example of each
orientation. Treat this as an initial test of transfer. Changing the person,
session or camera could change the outcome. No production setting, interval,
manual mark, kick definition or cadence fallback changed.

## Held-out performance

Each row averages two swim-level results equally. Lower loss and lower RMSE
are better. Position uses all six landmarks. Coverage is the observed
same-side hip and ankle fraction on the eligible clean-track criterion.
RMSE uses supported targets. Loss also accounts for missing targets.
Read the [methods](dense-motion-methods.md) for the formulas, controls and
all parameter ranges.

| Method | Mean loss | Pair coverage | Position RMSE | Speed RMSE | Regular speed RMSE |
|---|---:|---:|---:|---:|---:|
| Stable baseline | 1.1066 | 71.2% | 7.34 cm | 0.911 m/s | 0.229 m/s |
| Original single pass | 1.1126 | 67.6% | 8.57 cm | 0.924 m/s | 0.258 m/s |
| Two-parameter Bayesian | 1.0993 | 65.5% | 7.58 cm | 0.899 m/s | 0.203 m/s |
| Joint Bayesian | 1.2489 | 74.8% | 9.68 cm | 0.793 m/s | 0.327 m/s |
| Space filling | 1.3770 | 80.9% | 12.52 cm | 0.835 m/s | 0.365 m/s |
| Coverage rule | 1.2575 | 77.6% | 10.48 cm | 0.802 m/s | 0.315 m/s |

The coverage rule re-ranks the same Bayesian trials with a two-thirds floor
and a time-gap penalty. All rows above use the same evaluation loss within
a fold. The coverage rule can fail its training gate on a new swim.

| Held swim | Method | Loss | Observed pairs | Position RMSE | Speed RMSE |
|---|---|---:|---:|---:|---:|
| Front | Stable | 0.9582 | 360/428 | 9.00 cm | 0.867 m/s |
| Front | Joint | 1.1315 | 393/428 | 11.77 cm | 0.812 m/s |
| Back | Stable | 1.2549 | 277/476 | 5.68 cm | 0.956 m/s |
| Back | Joint | 1.3663 | 275/476 | 7.59 cm | 0.774 m/s |

- On Front, the 1,327 shared positions changed little, from 9.00 to
  9.06 cm. The new fit added 77 positions with 33.38 cm RMSE and lost
  five others. Inspect the ankles on frames 43–50 and 78, especially the
  85.9 cm error at frame 44.
- On Back, the 556 shared positions worsened from 5.37 to 6.09 cm. The
  new fit added 86 positions with 13.81 cm RMSE and lost 235. Inspect
  hip placement around frames 510 and 516.
- The speed comparison depends on the sample. The hand-derived hip speed
  was negative on 36 of 426 adjacent intervals, but never negative on
  the regular sample. One centimetre of differential click error across a
  single 60 fps frame contributes about 0.60 m/s. Errors on the 10 Hz
  regular sample increased overall. The data do not establish improved
  instantaneous speed or within-kick acceleration.

## Development and ablations

The selection used 2,567 placed coordinates on 236 Front and 192 Back frames.
The reviewer confirmed that the final point saved in the earlier foot-tip
field was the ankle. The corrected dataset preserves those clicks and keeps
a missing Front ankle at frame 32 blank. The supplementary evaluation includes
80 additional compatible hip and nose labels from 40 earlier frames. The
expanded comparison still favors stable on both held swims. See the
[label history](../data/motion-labels/README.md) for the two datasets.

| Training data | Trials per search | Best Bayesian trial | Training loss | Space-filling loss |
|---|---:|---:|---:|---:|
| Both | 60 | 37 | 0.9056 | 0.9121 |
| Back only | 80 | 37 | 0.9799 | 0.9847 |
| Front only | 100 | 58 | 0.7604 | 0.7717 |

All three training runs used the same stopping rule. Both controls received
the realized trial count, giving 720 outer-trial records including shared
starts. Every outer setting for the joint and space-filling searches crossed
20 confidence pairs with 32 trajectory choices. That represents 384,000
per-swim scores across the three training runs before deduplicating shared
computations. Cached raw predictions were reused between search arms and
folds. The confidence models, normalizers and selection were fitted anew
on the relevant training swim or swims.

**Was stable available to the optimizer?** Yes. The starting grid included
the exact stable crop and color settings, and the inner grid included direct
observations at 0.60 presence and 0.50 visibility. With both swims available,
stable averaged **1.0053** and the selected trial averaged **0.9056**. Front
improved from 0.9121 to 0.7083 while Back worsened from 1.0985 to 1.1029.
The optimizer minimizes the mean. In each held-out fold it chose settings
using only the other swim, where it also beat stable's training loss of 1.
It could not use the held swim to switch back to stable. Normalization
was fitted separately in each fold, so compare methods within the same
evaluation before averaging their results.

- The pooled lowest-loss fit used a 2.12% expansion, warmth 0.8461 and
  contrast 0.9648, the 0.75/0.90 cutoff pair and a square-root confidence
  curve without anatomy. It covered only 157/476 Back frames. Re-ranking
  with the original gap penalty chose the same outer proposal, visibility
  0.70 and direct observations, recovering 337/476. Adding the half-second
  limit did not change that selection.
- Pre-grouping fragments raised the clean Back count from 281 to 349.
  Updating silhouette area from straight references raised the clean Front
  count from 372 to 420. A group at Front frame 9 affected later results.
  The search therefore includes a policy restricted to in-swim groups.
- Uncertainty-driven seeds on uncalibrated Back 02 raised observed pairs
  from 359 to 445 of 547. Adaptive area alone reached 447. There is no
  independent accuracy comparison for this recording.
- Selecting between two MediaPipe VIDEO candidates via a torso guide and
  temporal path improved matched Front position error from 36.28 to 4.66 cm,
  but matched Back error stayed near 62 cm. The direct LiteRT network
  returns one skeleton per crop.
- Confidence calibration transferred unevenly. A quadratic dependence of
  variance on confidence shortfall scored best on Front, constant variance
  on Back. Anatomy improved Front position error slightly on matched data
  but slightly worsened speed error in the linear-variance comparison.
- In deliberate 11-frame gaps, harmonic fits reduced matched ankle depth
  error from 8.94 to 6.47 cm on Front and from 5.46 to 3.59 cm on Back.
  Half a period per flank worked best on Front and two periods on Back.
  These tests hide points after detection. Real equipment, visibility
  and identity failures do not behave like random clean gaps.

## Follow-up on hip depth and kick phase

A separate exploratory check asked whether the difference between a clicked
hip and the model's hip changes sign during a kick. It used the saved stable
positions. Each correction was fitted on the other swim's observed hip
residuals (clicked depth minus estimated depth) within accepted phases.
It changed only observed hips with an available phase, leaving other observed
hips unchanged. No missing position was filled.

| Correction | Front hip depth RMSE (cm) | Back hip depth RMSE (cm) |
|---|---:|---:|
| Stable, unchanged | 3.67 | 3.24 |
| Mean offset | 4.07 | 3.49 |
| Median offset | 4.21 | 3.35 |
| Cosine | 3.26 | 2.93 |
| Cosine and sine | 3.11 | 2.98 |
| Constant and cosine | 3.65 | 3.18 |
| Constant, cosine and sine | 3.53 | 3.26 |

The table includes all **223 Front** and **132 Back** supported hip clicks.
Only 168 Front clicks in 10 half-cycles and 54 Back clicks in four half-cycles
had phase information. The check smoothed ankle depth relative to hip depth
over 0.08 s and used consecutive opposite turns with continuous support,
at least 4 cm of excursion and duration 0.06–1.0 s. For elapsed fraction
`u` of a half-cycle, the regression used `cos(πu)` and optionally `sin(πu)`,
both multiplied by +1 on downkicks and −1 on upkicks. The coefficients
were fitted by least squares.

Constant offsets increased error on both swims. A phase term reduced
depth error here, but the data cannot separate click placement from pose
error or verify a benefit for speed and kick timing. This post-hoc check
left the optimization loss and production measurements unchanged. Its
script and `diagnostics/hip-phase-results.csv` are local follow-up files
under the study directory, outside the standard report generator.

## Local results

Open `out/pose-experiments/dense/studies/e0f6b7e1813816cd/swim-study.html`
for the illustrated report, videos and per-trial tables. The numerical
archive is `swim-results.zip` in the same directory. Extract
`swim-study-with-videos.zip` to move the report and all videos together. These generated files
remain outside Git. The [methods and reproduction guide](dense-motion-methods.md)
describes the modules and required recordings. The checks directory is
`out/pose-experiments/dense/checks/2607009e81e97706`.
