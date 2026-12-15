# Independent checks for SEM-01

From the repository root, run the checks against the complete output directory from `run.py`. Change `RESULTS` to audit a replay.

```sh
RESULTS=evidence/results
python3 evidence/check.py "$RESULTS"
# Optional full-inventory audit if all ten original class folders are present
python3 evidence/check.py "$RESULTS" --raw sem_run/sem_dataset
```

The verifier uses only the Python standard library. It exits with a nonzero status on failure. It works from exported files without importing the training or evaluation code.

## What the verifier checks

- Recompute the five SHA-256 values recorded in `lock.json` from the local `run.py`, `PROTOCOL.md`, `requirements.txt`, `manifest.csv` and `duplicates.csv`. Confirm seed 42.
- The manifest must contain exactly the frozen set of 472 unique label and JPEG SHA-256 pairs. The reference digest was computed directly from the two original folders before scoring. Sort the unique pairs by label then digest, encode each as `label<space>digest<LF>` in UTF-8, concatenate and hash with SHA-256. Paths, file digests and reported pixel digests must each be unique.
- Order films by ascending file SHA-256. The first 181 belong to training, the next 61 to validation and the remaining 61 to test. All 169 porous images belong to test. Every test image must have one row with the correct label and finite scores for both methods.
- Check that `validation.csv` covers the 61 validation films exactly once. Each score must be finite and nonnegative. With 61 scores, the 95th percentile using the higher order statistic is the 58th score in ascending order. Both saved cutoffs must match exactly.
- Read the 15 consecutive epochs in `epochs.csv`. Check that the earliest minimum validation MSE matches the saved epoch and the mean validation reconstruction score agrees with that minimum within a relative tolerance of 1e-12.
- For each method, count a porous prediction only when the score strictly exceeds the saved threshold. Recompute TP, FP, TN and FN. Compute image AUROC directly across all 10,309 porous–film pairs. A higher porous score earns one point and an equal score earns half a point. Compare counts exactly. Compare AUROC, recall, the film false-positive rate and the AE minus baseline AUROC difference within an absolute tolerance of 1e-10.
- Verify the full `failure.json` entry against the missed porous image with the lowest AE score. If none qualify, use the false-positive film with the highest AE score. Break ties by ascending path. If both sets are empty, require JSON null.

## Raw data audit

On 2026-12-15 the local [NFFA-EUROPE SEM v1.0](https://b2share.eudat.eu/records/qtq9v-ys023) folders contained 18,577 JPEG files with distinct filenames. Files with different byte lengths cannot be identical. Grouping by length and then comparing SHA-256 within each non-singleton group found 213 pairs, six triplets and three groups of four. These 222 groups account for 234 extra copies. No matching byte streams had conflicting class labels. This leaves **18,343 distinct JPEG byte streams** across ten categories.

Only the two classes below enter the comparison. The optional raw audit additionally hashes every file in these two folders and checks the first filename in lexicographic order for each retained digest.

| Folder | Original JPEGs | Extra byte copies | Unique byte streams |
| --- | ---: | ---: | ---: |
| Films_Coated_Surface | 308 | 5 | 303 |
| Porous_Sponge | 171 | 2 | 169 |

## Checks on the verifier

An in-memory test with the real raw filenames and hashes, synthetic pixel digests and synthetic scores reproduced AUROC 0.5 for tied scores and 1.0 for perfect separation. In a four-image example with film scores 0 and 0.5 and porous scores 0.5 and 1, the expected AUROC was 0.875. A cutoff of 0.5 yielded one TP, one FN, two TN and zero FP. The verifier rejected a repeated path, repeated pixel digest, wrong split, missing test row, nonfinite score, wrong AUROC and wrong TP count.

A second in-memory test used the real split and synthetic validation scores. It accepted the first of two tied best epochs, then rejected the later tie, a missing epoch, a missing validation image, a nonfinite score, an inconsistent mean validation MSE, each incorrect cutoff and each of five corrupted input digests. Failure-selection tests covered a lowest-scoring miss, a tie at the cutoff, a false-positive fallback and no error. Each deliberately incorrect selection was rejected.

These synthetic checks exercise the verifier only. The separate full run against `evidence/results` with `--raw sem_run/sem_dataset` passed on 2026-12-15. It confirmed epoch 15 and recomputed AUROC of 0.688816 for the baseline and 0.723543 for the autoencoder, rounded to six decimal places.

## Limits

The standard-library check verifies the supplied pixel digests for uniqueness without decoding JPEG pixels. The preprocessing run must check decoded images, crops and tile ancestry. The verifier checks consistency of exported values. It cannot establish when thresholds were fixed, authenticate the lock against coordinated edits, regenerate scores from pixels, refit the model or validate the bootstrap intervals. Exact hashes cannot exclude visually similar fields or repeated acquisitions. The source provides no reliable specimen or batch identifier, so the evaluation supports an image-level comparison only.

## Separate check of uncertainty

With the pinned NumPy installed, run `python evidence/check_intervals.py evidence/results`. This script independently sorts the sampled film scores and finds left and right insertion ranks for every sampled porous score. It uses the same paired resampling design and seed as the protocol. The three intervals matched the pair-matrix calculation within 1e-12 on both runs. This checks the implementation, without testing independence of the underlying images.
