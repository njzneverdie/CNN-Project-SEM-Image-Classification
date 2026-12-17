# SEM-06 · Recovering porous images at a strict film-error budget

Locked before computing SEM-06 scores. This is retrospective development on the same labeled images seen in SEM-03 through SEM-05. The prior data motivated these hypotheses. We have no untouched confirmation cohort. This protocol is prepared while the remaining SEM-05 acquisition checks run. The SEM-06 comparison uses unmodified images only. No settings depend on the remaining stress results.

## Decision and controls

Use the exact SEM-04 calendar split, 95 source films on eight 2013 days, 50 porous references on two 2014 days and 207 later images. Use all three existing rotations and the same separately calibrated **anchor** rule as SEM-05. Passing requires ≥40 of 71 porous hits and at most 6 of 136 film errors on the unchanged later images. Seven errors would exceed 5%. Report whether each film day also meets that limit. At three errors the previous texture anchor found 26 images. Report individual gains and losses against that baseline. Include July 1, its 11 historical misses, worst film day, day-mean error, dates and both error directions. Do not pick a threshold, pooling fraction, encoder layer or hyperparameter from later labels. Do not count patches as observations.

## Fixed scoring

Use the same 6,208-dimensional frozen native texture vector and 4×4 tile vectors. Only the bars-free field used in SEM-05 is allowed. No metadata, no new weights. Log ratio means log of the fifth film distance divided by the fifth porous distance, Euclidean throughout. When scoring a source porous example to set the anchor, exclude its full day from the porous library and refit any centering or projection without that day. No query may enter its own bank.

**Primary candidate, tile_quartile.** Each query tile compares with all 16 tiles of each eligible parent. Take the minimum within each reference parent, then the fifth distance across distinct parents of each class. Use the fourth-largest of 16 tile log ratios. This requires support across a quarter of the image. It is a custom image-to-class score inspired by [local descriptor matching](https://grail.cs.washington.edu/wp-content/uploads/2015/08/boiman2008ido.pdf) and [PatchCore](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf). The score uses two labeled classes. It does not localize defects.

**Controls and ablations.** Report all of the following alongside the primary. Use no test-dependent selection.

- texture and pyramid reproduce the two old anchor rules, including their full image calls.
- tile_mean and tile_max aggregate the same 16 tile scores by arithmetic mean and maximum. The maximum tests the cost of allowing one tile to trigger a call.
- early, middle and late use only the native mixed2, mixed7 or mixed10 pair of mean and standard deviation blocks. Normalize each pair to unit length before computing its log ratio. This isolates dependence on representation depth.
- centered uses native features, subtracts the mean of the two source class centers and normalizes each result to unit length before the same log ratio. Each class center averages within days then across days. This is a day-balanced adaptation of [SimpleShot](https://arxiv.org/abs/1911.04623).
- day_axis projects the native vector onto the unit vector pointing from the film center to the porous center, after subtraction of their midpoint. This is a supervised source-day control for the 41 vs 9 porous imbalance.

In each rotation, let F be the 95th percentile of the held-out source film scores. P is the equal-weight mean of the two source porous day medians scored without their own day. The cutoff is F + max(0,P−F)/2. Divide each query's signed excess by the calibration interquartile range, floored at 1e−12. Use linear percentiles. Take the median over three rotations and flag strictly above zero. Keep the original rule unchanged even if P falls below F.

## Low-error evaluation

Compute AUROC and area under the empirical ROC from 0 to 0.05 divided by 0.05, with tied scores grouped, linear interpolation at the edge and no chance correction. See [Narasimhan and Agarwal](https://proceedings.mlr.press/v28/narasimhan13.html). Separately calculate the hindsight maximum number of hits at ≤6 errors with no splitting of ties. That diagnostic is never a deployment result. Retain per-query scores, all calibration details and the full ROC for audit. Check per-source-day sensitivity for the baseline and primary by omitting each of the eight film days without reassigning folds. Mark empty calibration folds unavailable. Each remaining source-positive fold must still have two dates to estimate the positive anchor. Results describe these dates alone. Same-day dependence, selection and temporal changes preclude a 5% population guarantee.
