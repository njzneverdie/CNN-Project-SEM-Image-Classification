# SEM-02 · Exploratory comparison decided before scoring

2026-12-15, Los Angeles. SEM-01 already exposed the porous images and motivated these changes. This comparison reuses the collection. It is exploratory even when dates are held out. No external registration and no promise of an independent replication cohort.

## Eligibility and grouping

Use the same 472 unique images as SEM-01, verified by path and SHA-256. Restrict the primary comparison to images with a legible instrument date. Report exclusions and coverage by category. The date is a conservative acquisition proxy. It is not a specimen ID. Never pass dates, labels, filenames or footer pixels into the feature extractor.

Join images with a common date or a Pearson correlation ≥0.99 between grayscale thumbnails (x 0:1023, y 0:576 resized to 128×72 with Lanczos), taking connected components before excluding missing dates. Also join exact matches of the scoring inputs. Assign whole components to five folds by decreasing size, greedily balancing both class counts relative to totals. No fold may lack either class. The test fold rotates through all five folds. Use the following fold cyclically for film calibration only and the other three for film fitting only. Each eligible image gets one test prediction per method. Also run a sensitivity check with identical eligibility, joining similar images but ignoring dates for the non-neural-training methods. This second design deliberately permits date overlap.

## Fixed methods

Use an almost full-width strip [0,1023) × [32,544), away from lower annotations. Lanczos to 128×64 grayscale. Use only a deterministic image transform for feature caching, with training banks and score normalization rebuilt in each fold.

1. Brightness and contrast. Same train-only squared z-score sum as SEM-01.
2. Refit the SEM-01 autoencoder at seed 42, Adam 0.001, batch 32, 15 fixed epochs, two 64×64 tiles. No calibration-driven checkpoint selection. Compare mean tile MSE to maximum tile MSE using identical fitted weights.
3. Primary candidate, global deep 5-NN. Replicate grayscale as RGB, bilinearly upsample the same 128×64 pixels to 384×192 for frozen ImageNet InceptionV3 mixed7, mean pool and L2 normalize. Use Euclidean distance to the fifth nearest training film. Never load the SEM-trained classifier.
4. Local tests inspired by PatchCore. Split the same feature map into 2×4 disjoint spatial bins, mean pool and L2 normalize each. For each bin find the nearest training film bin anywhere. Compare mean and maximum of eight distances. No coreset or reweighting.
5. Resolution control. Repeat global 5-NN using a direct 384×192 Lanczos resize of the same strip. Field-of-view diagnostic for the brightness baseline only, use the middle 512×512 square of this strip resized to 64×64. No model search or post-test change of sign.

## Evaluation

Higher means less like the reference films. For every method use a separate calibration rank p = (1 + count of calibration scores ≥ score)/(n + 1). Flag at p ≤ 0.05. This finite-sample rule does not guarantee a 5% realized error rate on correlated images. Report pooled out-of-fold flag counts, film false-positive rate and porous recall. The primary comparison is equal-fold mean of within-fold image AUROC (ties worth half) for global 5-NN versus mean AE. Show all five values, the paired differences and range. Do not pool raw scores from different training banks.

Secondary outcomes include equal-fold mean of the best empirical recall with ≤5% test film false positives on each ROC (descriptive only, no operational cutoff chosen), and AUROC weighting every date equally within each class per fold. The folds share training data. Do not interpret their spread as a confidence interval. Track the old failure if eligible and identify the lowest raw-score porous miss in each fold of the primary candidate, breaking ties by path. Report all methods including regressions. No claims of defect detection or cross-specimen transfer.
