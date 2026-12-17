# Reproduce SEM-06

Work from the **codex-sem** directory in the same checkout as the archived results. The [primary](PROTOCOL.md) and [supplemental](TAIL_PLAN.md) analyses both score the same unmodified images. Neither requires the synthetic perturbations. Preserve the source folders and use a new destination for every replay.

## Check the release without images or dependencies

Use Python 3.10 or later. These commands recompute the scores' implications, including calibration, strict decisions, per-day counts, the ROC with ties and both low-error diagnostics. They also check the exported file hashes and run deliberate corruption tests. [Scope of the offline checks](VERIFY.md)

```sh
python3 -B -I -S evidence/v6/verify.py evidence/v6/results --self-test
python3 -B -I -S evidence/v6/verify.py evidence/v6/tail --tail --self-test
python3 -B -I -S evidence/v6/tables.py evidence/v6 tables-check.md
diff -u evidence/v6/TABLES.md tables-check.md
```

## Start from the public images

The [NFFA-EUROPE SEM v1.0 record](https://b2share.eudat.eu/records/qtq9v-ys023) supplies the film and porous images. The initial download and the first use of the frozen Keras InceptionV3 weights need network access. Use the same [environment](../requirements.txt) as the earlier rounds, tested here with Python 3.12.13 on macOS. The reference fingerprints are strict. Differences in hardware or library arithmetic can stop replication. Do not overwrite an output or relax a failed numerical check.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r evidence/requirements.txt
python -B evidence/fetch.py sem_run/images
python -B evidence/v6/replay.py sem_run/sem06 --images sem_run/images
```

This path runs the original encoder, native texture extraction and the two crop grids from SEM-05. Keep all 30 batches of 4×4 tiles. The final pooled pyramid array alone cannot reproduce neighborhood matching. The reference analysis uses 352 dated parents from the 472-image inventory. No image or learned feature array is in the release.

## Reuse earlier caches

After a complete [SEM-05 rebuild](../v5/REPLAY.md) including the zoom batches, the following avoids repeating the encoder. The SEM-05 option `--skip-stress` also produces the two inputs needed here.

```sh
python -B evidence/v6/replay.py sem_run/check06 --cache sem_run/rebuild/features.npz sem_run/rebuild/zoom
```

Both paths run unit tests, generate both study directories and invoke the offline checks. The [feature checker](FEATURE_CHECK.md) reconstructs all primary scores. The [supplemental checker](check_tail.py) repeats training through the recurrence of the source projections, solves for directions by least squares in the training span and verifies losses, film weights and query scores. It uses a separate implementation of the fractional boundary and a strict absolute difference below 10⁻⁸.

The runner compares all CSV and JSON bytes and the [Markdown tables](TABLES.md) with the archive. It reports the PNG byte comparison separately because fonts vary. A local cache replay can test downstream arithmetic and role assignment. It does not independently validate unknown acquisition conditions or specimen identity.
