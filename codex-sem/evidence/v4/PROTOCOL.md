# SEM-04 · Design fixed before new features and scoring

15 December 2026, Los Angeles. This follow-up deliberately targets an already observed failure. No fresh test set is available. We know SEM-03 decisions and have looked at historical subgroup and date diagnostics, including strong same-day neighbors and the smaller raw distance of hard cases to films. We will not use date, instrument text, magnification, work distance, filename, hard-case membership or other target images as prediction features. No adjustment to a boundary after seeing new predictions.

## Endpoints

Keep the [four SEM-02 date folds](../v2/results/splits.csv), fixed cropped inputs, linked images and all 352 dated originals, including the marked field. Primary evaluation pairs the same film and porous fold. The hard set is all July 2015 porous paths never flagged by any of the 20 [SEM-03 strategies](../v3/results/july.csv). Check that its size is 11. Report rescues there and on the other 39, gains and losses relative to raw median, overall hits, film errors, pooled FPR, mean of daily FPRs, worst day, per-fold counts and within-fold AUROC with half credit for ties. A score is more porous when larger. Never optimize an ROC point on these images.

**Full success** means fewer than 5% pooled film errors (at most 11 of 231), at least one of 11 rescued, at least 22/50 July hits and at least 80/121 total hits, matching or exceeding the previous raw median totals. Report each condition even if the joint test fails. A separate check asks whether each fold individually stays below 5%. A silent classifier cannot qualify. These are observed limits, with no guarantee about the next day.

## Frozen representations and training

Raw is the normalized high-resolution mixed7 mean from SEM-03. Texture uses the same 384×192 image and frozen ImageNet InceptionV3. At mixed2, mixed7 and mixed10 separately compute each channel's spatial mean and population standard deviation. L2 normalize each of six blocks, concatenate and normalize. No fine tuning, fitting transforms across images, or new data. Statistics across locations describe texture and discard spatial order. They may also encode acquisition artifacts.

Hold one film fold and one porous fold out. Rotate the remaining three film folds exactly as in SEM-03, taking one for calibration and two for the film bank. For each method score the calibration and test sets using the very same bank. Supervised arms may use all porous images on the other three dates for fitting. These dates never overlap calibration films or either held-out class. Calibration always uses films only. Diagnostic changes to pairing must refit from scratch without the held-out groups.

| Score | Fitting data | Definition |
|---|---|---|
| raw5, texture5 | film only | Fifth smallest Euclidean distance |
| relative | film only | Texture fifth distance divided by the median local scale of the five nearest films. Each scale is the fifth distance to bank films from another date. Floor the denominator at 1e-12. |
| prototype | both classes | Squared texture distance to the film center minus that to the porous center. Each center averages its unnormalized daily means equally. |
| raw_ridge, texture_ridge | both classes | Linear ridge with unpenalized intercept, porous +1, film −1. Within each class give days equal total weight and images on a day equal weights. Each class gets half the total weight. Minimize weighted squared error plus 0.001 times the squared coefficient norm. |
| ratio | both classes | Fifth distance to films divided by fifth distance to porous references in texture space, using the same floor. |

## Operating rules

For a query compute each rotation rank (1 + count of calibration scores ≥ query score) / (1 + calibration count). Pooled rank adds exceedance counts and denominators across rotations before adding one to each. Median takes the middle of three ranks. Unanimous uses the largest rank. Use fixed median at 0.05 and 0.025, pooled at 0.05, 0.025 and 0.01, unanimous at 0.05. Flag at or below the boundary. Use exact fractions to preserve ties. AUROC uses negative combined rank. The 0.025 and 0.01 margins are conservative stress tests of the 5% budget. Cross-fitted ranks under date shift are empirical, without a formal false-positive guarantee.

**Primary film-only candidate** is relative with pooled 0.025. **Primary label-assisted candidate** is texture_ridge with pooled 0.025. All remaining combinations are secondary. Include raw5 median 0.05 as a required exact SEM-03 decision control. Record all 42 outcomes with the same criteria regardless of which works.

## Sensitivity and audit

Repeat every comparison for each of the four cyclic offsets between film fold and porous fold, including the historical pairing. With film fold f, porous fold is (f + offset) mod 4. Each offset has 352 predictions and each image appears once per offset. Report range and individual totals. Never pool the four offsets into 1,408 independent images. The alternative pairings test dependence on which source dates are available. They do not create new dates.

Check reference membership, date and known field separation, hash provenance, rank arithmetic, all summary counts, individual hard cases and agreement with SEM-03. Independently recompute distances and ridge solutions, test rejection of corrupted outputs and repeat from JPEG in a second environment. Keep data, feature caches and weights local. Write paper links, exact methods, issues, results and limitations to Markdown.
