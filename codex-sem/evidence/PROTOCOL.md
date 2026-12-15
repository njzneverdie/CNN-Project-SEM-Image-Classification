# SEM-01 · Rules fixed before fitting or scoring

2026-12-15, Los Angeles. Local specification after file inventory and duplicate audit. This is an internal record, not an externally registered study. The earlier classification project used the same collection. These holdouts apply to this new comparison only.

## Question and sample

Does reconstruction error rank a porous-sponge image above a held-out film more often than a brightness/contrast score? Use two complete, manageable surface-morphology categories in the [original NFFA-EUROPE SEM v1.0 release](https://b2share.eudat.eu/records/qtq9v-ys023). Films are the larger reference pool. Porous images are the contrasting category. Neither implies good or defective material. Ignore the other eight categories. No new data, synthetic defects, pretrained SEM weights, auxiliary labels or model search.

1. Check all 308 Films_Coated_Surface and 171 Porous_Sponge JPEGs. Hash file bytes and decoded grayscale pixels with dimensions. Keep the first relative path lexicographically per identical pixel group. Stop on conflicting labels, unexpected counts or identical processed inputs. Audit only for integrity before fitting.
2. Order the 303 unique films by file SHA-256 ascending. Assign 181 train, 61 validation, 61 test. Put all 169 unique porous images in test. No reliable specimen, series or batch identifier. This cannot exclude similar fields of view or demonstrate specimen, acquisition or batch generalization.
3. Convert to grayscale, take a centered square of side floor(0.8 × shorter side) to reduce edge annotations, resize by Lanczos to 128 × 128 and scale by 255. Use the same pixels for both methods. Divide into four non-overlapping 64 × 64 tiles **after** assigning the parent. Each parent contributes one score and one vote.

## Fixed comparison

- Baseline uses the image mean and population standard deviation. Standardize both against training films only (population SD, floor 1e-8). Score by the sum of the two squared z-scores.
- Use the existing Keras convolutional autoencoder from the companion Defect Detector notebook, cell 27. Three 3 × 3 ReLU conv/max-pool stages (32, 64, 128), three stride-2 transpose convolutions (128, 64, 32), sigmoid output. Start from random weights. Adam 0.001, MSE, 15 epochs, batches of 32 tiles, seeded permutation each epoch, CPU, seed 42. Retain the earliest minimum validation MSE. Score by mean squared reconstruction error over all four tiles.
- For each method, fix the empirical 95th percentile of validation film scores (higher order statistic) before scoring test. Flag strictly greater values. No sign reversal, recalibration, model change or data selection after test. Store the settings, thresholds, data and code hashes before evaluation. A clean replay checks reproducibility only.
- Primary outcome is image AUROC (porous positive, ties worth half), and AE minus baseline. Report paired 95% percentile intervals from 2,000 stratified bootstrap resamples of test images with seed 42. Intervals condition on the fitted models and assume independent images. Also report TP/FP/TN/FN, porous recall and film false-positive rate at the fixed thresholds. Do not infer defect accuracy.
- Failure rule takes the missed porous image with **lowest AE score**, tie by relative path. If none, take the highest-scoring false-positive film. If neither exists, report no threshold error. Show both scores and cutoffs. No visual selection.

## Acceptance

A clean replay from the public files with checked splits and recomputable scores, one comparison figure, one documented failure if present, and two real uses recorded separately with evidence. A script, contact shortlist, rehearsal or unsent draft counts as zero uses. Any corrections go in the [log](LOG.md). Do not revise this file based on the results.
