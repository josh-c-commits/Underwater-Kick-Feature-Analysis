# Swim analysis experiment status

**December 2026.** The first dense-label study and both leave-one-swim-out
folds are complete. Use the [stable workflow](../README.md#quickstart) for
measurements. The [results](dense-motion-results.md) and
[methods](dense-motion-methods.md) document the evidence behind that choice.
The [measurement decisions](measurement-decisions.md) remain in force.

## 1. Labels and individual checks completed

| Question | What was tested | Decision |
|---|---|---|
| How should we sample motion? | Collect six landmarks on regular frames, around candidate reversals and through a dense second. | Keep the ankle as the distal point. Preserve the [original sample and label history](../data/motion-labels/README.md). Report the regular subset separately. |
| Can a broken silhouette be recovered? | Group fragments before the swimmer-size test. Estimate area from straight, fully visible references. Try extra seeds near high tracking uncertainty. | Restrict grouped proposals in the joint search to the eligible swim. Keep manual identity marks. Thresholds remain experimental. |
| Can the model disambiguate swimmers? | Compare the direct network's single skeleton with a separate path through two-pose VIDEO detections. | Review identity manually. A second candidate can be a duplicate. |
| Does confidence predict error? | Fit constant variance, three power curves and shrunk confidence bins using training swims. Compare independent joints with a soft anatomical penalty weighted 0.8 against unit measurement and motion terms. | Neither variance model choice nor anatomical linking transferred consistently. |
| Which curve fills a gap? | Compare independent X and depth fits and mask blocks of 1, 5 or 11 frames. Test harmonic windows of 0.5, 1 or 2 periods per side. | Keep artificial masking results separate from natural failures. Retain the production cadence rules. |

## 2. Joint optimization completed

The [initial reconstruction search](pose-experiment.md#joint-reconstruction)
compared direct observations and 16 ordered X/depth combinations. The
[dense search](dense-motion-methods.md#outer-search-and-controls) added
spectral window choices and a confidence-weighted smoother. Each crop,
tracking, color and smoothing proposal was evaluated against 20 confidence
pairs and 32 trajectory choices. The primary score charges for unsupported
targets without an explicit frame-count term. A second ranking applies the
two-thirds gate and a continuous timestamp gap penalty to the same trials.

The pooled run stopped after 60 proposals, Back-only training after 80
and Front-only training after 100. The two-parameter optimizer and the
space-filling search received the same trial budgets in each comparison.

### Provisional stopping rule used in this study

Count each distinct outer configuration once, after completing its inner
grid. Start checking after at least max(60, 5 × number of free outer
parameters) proposals. Stop when the best feasible training loss improves
by less than 1% per 20 proposals in two consecutive non-overlapping windows
(less than 0.05% of the starting loss per proposal on average). Compare
each window to its own starting incumbent. A window with no feasible
starting point cannot establish convergence. Report exhaustion of the
search space separately. Use the same rule in every fold and match the
controls to the realized proposal count. This provisional rule can stop
on plateaus. Preserve the improvement history for sensitivity checks.

## 3. Leave-one-swim-out check completed

Each fold held out one whole recording. Confidence calibration, error
normalization, selection and stopping used the other recording. The held
swim supplied its own pool geometry, side, manual identity and interval.
The frozen choice was then scored against its labels. Each swim gets equal
weight in the [summary](dense-motion-results.md#held-out-performance).
Joint search lost to stable on each held swim. Both recordings had already
influenced development and each orientation occurs only once.

## Remaining validation work

1. Reserve fresh recordings before tuning. Define the target population,
   keep copies and crops of one swim together and record session and swimmer
   identity. Collect each swim's calibration, timing, tracking inputs and
   [new ankle labels](measurement-validation.md#dense-labels-around-reversals).
2. Measure repeated-click variability and assess reversal timing and speed
   against independent observations. Check the exploratory hip phase
   correction on new data before changing an error definition.
3. Revisit gap costs, tracking thresholds and confidence calibration on
   more swims. Keep the 0.08 s hip window fixed for now. Its effect is
   present in the score, but a fixed window cannot establish the best width.

Independent tuning of hip smoothing, interpolation limits and Kalman noise
parameters remains deferred. Leave-one-session-out, leave-one-swimmer-out
and jackknife+ intervals also remain deferred. The two folds do not
establish prediction interval coverage.

### Background

- [Grouped splits](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.LeaveOneGroupOut.html)
  and [nested model selection](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)
- [Barber et al., Predictive inference with the jackknife+](https://arxiv.org/abs/1905.02928)
- [Lee, Barber and Willett, Distribution-free inference with hierarchical data](https://arxiv.org/abs/2306.06342)
