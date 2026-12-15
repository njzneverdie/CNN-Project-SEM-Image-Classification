# SEM-04 · Reproducibility notes

Use the **codex-sem/** directory of the Codex branch or distribution ZIP. All source controls for earlier rounds are included. Use a fresh writable directory outside the versioned evidence for outputs. Raw images, feature arrays, virtual environments and model weights are intentionally excluded.

## Audit the recorded results offline

```sh
python3 -B evidence/v4/verify.py evidence/v4/results --self-test
```

Only Python 3.10+ and the repository files are needed for this audit. It reconstructs all four pairings and 42 strategies from recorded scores and checks the original SEM-03 flags. It cannot establish where a feature came from. The full run checks features separately.

## From public JPEGs

Use Python 3.12 and [the pinned versions](../requirements.txt). [The download script](../fetch.py) retrieves only the two NFFA archives (about 317 MB) and checks archive digests. Keras downloads the frozen ImageNet InceptionV3 weights (about 88 MB) if absent. Skip the fetch line if the same raw folders already exist and pass their parent directory to the replay program. The encoder checks the 472 JPEGs against the manifest.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r evidence/requirements.txt
python evidence/fetch.py sem_run/sem_dataset
python -B evidence/v4/replay.py sem_run/sem_dataset sem_run/fourth
```

The [replay program](replay.py) refuses a pre-existing output directory. For a second run choose a fresh name, e.g. sem_run/fourth_b. For an existing, verified SEM-03 checkout the optional command below reuses two caches, re-extracts the SEM-04 texture representation and performs all downstream checks.

```sh
python -B evidence/v4/replay.py sem_run/sem_dataset sem_run/fourth_b --prior sem_run/second/features.npz sem_run/third/features.npz
```

## What runs

1. [Encode](../v2/encode.py) the fixed 384×192 crops, [rebuild](../v3/features.py) the previous representations and [extract](texture.py) the 6,208-dimensional texture vector. The three layers have 288, 768 and 2,048 channels. Compare the mixed7 mean block against the old embedding.
2. [Run the fixed study](study.py), rebuild the [decision tables](VERIFY.md) with exact fractions, and independently check [all component scores](SCORE_CHECK.md). Compare the entire result directory to the checked-in copy before any downstream audit reads it. The outputs include [bank membership](results/banks.csv), [distances and discriminant scores](results/scores.csv) and [file digests](results/design.json). Each id is a zero-based [manifest](../results/manifest.csv) index. The porous members are eligible only in the labeled arms.
3. Recompute the [undated stress check](STRESS_CHECK.md), [calendar and linked-field refits](FORWARD_CHECK.md), and [local-pattern confirmation](GUARD_CHECK.md). Run separate numerical checks for all three. Every query, including disagreements, contributes to its denominator.
4. Reconstruct the [original cases](CASES.md), [date distribution summaries](SHIFT.md) and [error investigation](ERRORS.md). The transcribed templates are fixed. Rerunning them does not establish independently that every printed field was read correctly.
5. Compare all exported CSV and JSON files to the release and rebuild [the chart](comparison.png). The chart may render differently with other fonts. The numerical checks fail closed on changes to pinned inputs, feature hashes or output bytes.

## Environment and implementation issues

Tested in two Python 3.12.13 environments on one Apple Silicon Mac with the same download and cached, hash-checked weights. The existing dataset, historical splits, labels, prior decisions and calibration roles remain fixed. No claims of hardware-independent bit identity, independent new data or external validation follow from this replay.

- The first extraction stopped before scoring because a manually copied raw feature digest had 62 characters. The extractor now reads both expected hashes from the [reviewed SEM-02 design](../v2/results/design.json). Exact input matching remains enforced.
- A default multithreaded BLAS trial took longer and changed ridge scores by up to 9.993 × 10⁻¹⁶. Only scores.csv and its digest in design.json differed. All ranks, flags and aggregated results were identical. The released replay sets OPENBLAS_NUM_THREADS and VECLIB_MAXIMUM_THREADS to 1 in subprocesses. This setting concerns numerical reproducibility, independent of scoring choices.
- The first LBP ramp test found six mismatched bins after an affine intensity change. Roundoff in diagonal interpolation moved exact ties across the comparison. Before scoring any images with this descriptor, the pixel comparison was changed to allow 1e-10 gray units of numerical error. The flat, rotation and intensity tests passed. The independent implementation reproduced all 14,080 descriptor elements and all reported decisions.
- The score and decision audits deliberately perturb inputs and verify that the checks reject errors. Separate tables and code describe the calendar, undated and agreement tests because each asks a different question. For nonidentical numerical replay, preserve the mismatch and investigate the platform, feature arrays and affected decisions before making comparisons. Do not overwrite published files.
