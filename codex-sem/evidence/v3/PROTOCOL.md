# SEM-03 · Design frozen before new scoring

2026-12-15, Los Angeles. The previous run exposed all four positive dates, especially 2015-07-01. This is an exploratory repair study on the same images. A replay checks computation only. The goal is to recover misses without hiding extra false alarms or sacrificing other days.

## Fixed data and comparisons

Keep the SEM-02 date folds, 231 films, 121 porous images, 120 undated exclusions, linked fields and 384×192 input strip. No new data, fit to porous labels, test-day normalization across images, or test threshold search. Within each outer fold, exclude all its dates before forming any film bank or calibration set. Use the three other film folds in rotation. For each rotation, two folds form the bank and one calibrates. Keep the original cyclic rotation as control. Every image gets one held-out decision per strategy. Store all component scores and roles.

**Primary candidate** uses histogram equalization with day-balanced cross-calibration. Compare against raw high-resolution global 5-NN with the original single calibration fold. Primary readouts are hits among the July 50 and false alarms among the 57 films in that fold. A *useful recovery* must recover at least one July hit with ≤2/57 false alarms and keep total hits ≥61/121 and false alarms ≤23/231. Separately check the stricter pooled 5% target (≤11/231). These are analysis criteria, not a deployment guarantee. Report all outcomes, the number lost/gained on the other three dates, and foldwise rates. Other variants are diagnostic, never relabeled as the primary candidate.

## Representation ablations

Use the same frozen ImageNet InceptionV3 mixed7 and Euclidean distances as SEM-02. No fitting of the backbone. All transformations operate on one grayscale image at a time, before RGB replication.

- raw — SEM-02 high-resolution global fifth-neighbor distance.
- equalized — same pipeline, with global 8-bit histogram equalization using the cumulative histogram minus its first nonzero value, rescaled and rounded to [0,255].
- percentile — same pipeline, clipping the per-image 1st and 99th percentiles to [0,255] with linear interpolation between and rounding. Keep the original for a zero span in either normalization.
- local_low — SEM-02 local_max at its original 128×64 detail, upsampled before encoding. For each of eight spatial bins take the nearest training bin, then the largest of those distances per image.
- local_high — use the same local_max method on the directly resized 384×192 input. This tests whether the local score benefits from finer detail.

## Calibration ablations

For each representation and each test image let b_j be the number of held-out calibration films with score ≥ that image's score under bank j, and n_j the number of calibration films. Each day appears as calibration in exactly one rotation. Use all four rules at the fixed 0.05 boundary. Equal scores count against flagging.

1. single — use (1+b_j)/(1+n_j) for j=(outer+1) mod 4, matching SEM-02.
2. pooled — use (1+sum b_j)/(1+sum n_j), a cross-conformal style rank.
3. balanced — compute the mean of per-day exceedance fractions b_d/n_d across all non-test film days. Convert to (1+N×mean)/(1+N), with N the total calibration image count across rotations. This empirical score retains one image of smoothing and gives dates equal mass. It is not hierarchical conformal inference.
4. median — take the median of the three single-rotation ranks. This robust vote needs two of three to flag.

Flag at rank ≤0.05. These aggregated ranks are heuristics, not valid p-values under arbitrary drift. No target density ratios are available. An additional diagnostic reports the non-randomized hierarchical 95% quantile feasibility floor 1/(G+1) for G distinct calibration groups. It is not a competing predictor.

## Reporting and checks

For ranking use the continuous distance for single and the negative aggregate rank for pooled, balanced and median (half credit for ties). Report mean within-fold AUROC, per-fold counts and best observable recall at film FPR ≤5% from each test ROC, for diagnosis only. Also report false alarms per film date and average over the 14 film dates. Keep July IDs and all original decisions, including the earlier named failure. Check that raw/single and local_low/single reproduce the old decisions and distances. Inspect the original cyclic cutoff and the other two rotations without selecting one. No performance intervals treating images or the four overlapping training folds as independent.
