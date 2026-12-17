# Reproduce SEM-05

The full replay includes the original field and six deterministic query transformations. See the [paired results](STRESS_TABLES.md) and [offline stress audit](STRESS_AUDIT.md).

Run from the **codex-sem** folder. The [protocol](PROTOCOL.md) defines two primary comparisons. [Scale, time and image perturbations](FOLLOW_UP.md) and [day sensitivity](DAY_PLAN.md) are exploratory. Keep all raw images, archives, feature vectors and environments outside version control.

## Audit the recorded results first

Python 3.10+ is enough for the main table check. No network or image files are needed.

```sh
python3 -B evidence/v5/verify.py evidence/v5/results --self-test
python3 -B -I -S evidence/v5/audit_stress.py evidence/v5/stability --self-test
```

This checks image roles, ranks, thresholds, confusion counts, dates, ties, the 11 prior misses, the old control and the release fingerprints. It starts from archived scores. It cannot independently prove how the images were encoded. See [full validation scope](VERIFY.md).

## Rebuild from public images

Use a fresh output directory for each run. This reference build uses Python 3.12.13, NumPy 1.26.4, Pillow 11.3.0 and TensorFlow 2.16.2. [NFFA-EUROPE SEM v1.0](https://b2share.eudat.eu/records/qtq9v-ys023) supplies the two original folders. The download helper retrieves the source images. Keras retrieves the InceptionV3 weights on first use. Both require network access if missing. The [previous replay notes](../v4/REPLAY.md) give the download and platform details.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r evidence/requirements.txt
python -B evidence/fetch.py sem_run/images
python -B evidence/v5/replay.py sem_run/images sem_run/rebuild
```

The runner starts with the frozen second-round and fourth-round encoders. It verifies all 472 JPEG entries and uses the 352 dated images for these comparisons. Its scale audit uses the fixed glyph dictionary from manual transcription. It does not independently infer unreadable instrument settings. No learned parameters are refit on later dates. The runner checks the numerical exports byte for byte. The plot may use a different system font. Exact feature hashes detect platform drift and can fail with a different CPU, library build or floating-point path. Do not remove a failed check to obtain a matching report.

For the main study and the scale, chronological and day sensitivity analyses only, add `--skip-stress`. This skips seven additional neural network passes over the 207 later images. The lightweight grayscale diagnostic still measures every condition. It still encodes 7,040 additional crops. The full version requires 30,429 more image views. Save space for local caches and expect the neural network steps to dominate CPU time.

## Reuse a local run

The optional inputs below point to **complete** caches. They are never included in the public package. Replaying from them verifies calculations downstream of the supplied features. Use a new output directory. A cache replay is a weaker test than starting again with the JPEGs.

```sh
python -B evidence/v5/replay.py sem_run/images sem_run/check \
  --prior sem_run/rebuild/v2.npz sem_run/rebuild/features.npz \
  --zoom sem_run/rebuild/zoom --perturb sem_run/rebuild/perturb
```

If a long inference was interrupted, repeat the relevant command below using the original paths. Only restart the zoom command if the final `features.npz` in its output folder has not been written. Both scripts validate existing batch identities and fingerprints. An incomplete or corrupt batch must be investigated and preserved separately before restarting. After the missing batches are complete, use the cache replay command.

```sh
python -B evidence/v5/zoom.py sem_run/images sem_run/rebuild/features.npz sem_run/rebuild/zoom
python -B evidence/v5/perturb.py sem_run/images sem_run/rebuild/perturb
```

## Checks by stage

| Stage | What the audit independently checks |
|---|---|
| [Rank saturation](SATURATION.md) and [acquisition support](SUPPORT.md) | Prior calendar ordering, class overlap and field representatives |
| [Scale transcription](MAGNIFICATION.md) and [intensity](CONTRAST_CHECK.md) | Printed scale, pixel spacing and direct grayscale arithmetic |
| [Image views](VIEW_CHECK.md) and [features](EMBEDDING_CHECK.md) | Tile order, pixel values, parent identity, vector pooling and reference distances |
| [Scale matching](MATCH_CHECK.md) and [sequential feedback](STREAM.md) | Physical spacing, date eligibility, labels and score reconstruction |
| [Acquisition dates](DAY_EFFECTS.md) | Full and reduced source libraries, unavailable calibrations and exact date resampling |
| [Field registration](FIELDS.md) and [texture detail](DETAIL.md) | Translation, center and ring correlations, residuals and orientation controls |
| [Brightness decomposition](BRIGHTNESS.md) and [range repair](RANGE.md) | Separately change numerator and denominator, recompute calibrated ranks and keep all failed tests |
| [Image stress](STABILITY_CHECK.md) | Frozen calibration, query-only changes and direction of every change in prediction |

The replay helper refuses to write into the evidence tree. A clean environment here means a separate virtual environment on the same computer. It does not imply independent collection, new labels, or a cross-platform replication.

## Repeat the short final batch from JPEGs

This optional check re-encodes the last three parent IDs in manifest order under all seven conditions using the original batch layout. It tests the short batch at the end of every condition and compares arrays and their fingerprints exactly. It samples 441 of 30,429 views. The same encoder is reused.

```sh
python -B evidence/v5/recheck_last_batch.py sem_run/images sem_run/rebuild/perturb
```
