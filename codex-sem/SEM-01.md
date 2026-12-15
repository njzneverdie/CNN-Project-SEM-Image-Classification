> Historical comparison. A later [field audit](evidence/v2/AUDIT.md) found a repeated view across validation and test. See [SEM-02](README.md) for the revised evaluation.

# Can an autoencoder distinguish porous SEM images from films?

I tested whether reconstruction error separates two scanning electron microscopy (SEM) image categories better than brightness and contrast. **The autoencoder flagged 23 more porous images overall, at the cost of 12 extra false alarms.** The ranking advantage remains uncertain.

![ROC curves for both scores and the lowest-scoring porous image missed by the autoencoder](evidence/comparison.png)

| Image-level result | AUROC (95% interval) | Porous flagged | Films falsely flagged |
| --- | --- | --- | --- |
| Brightness + contrast | 0.689 (0.620–0.754) | 40/169 | 0/61 |
| Convolutional autoencoder | 0.724 (0.642–0.800) | 63/169 | 12/61 |

The paired AUROC difference was **+0.035** (95% bootstrap interval **−0.065 to +0.132**). Both methods missed a porous image where most visible structure lay near the edge. The center crop retained little of it. [Inspect this failure and the full results](evidence/REPORT.md).

## Data and design

I used two complete folders from [NFFA-EUROPE SEM v1.0](https://b2share.eudat.eu/records/qtq9v-ys023). Removing seven duplicate copies left 472 images. I fit both methods on 181 films and used another 61 films to fix each 95th-percentile cutoff. The test set held 61 films and all 169 porous images. I assigned original images before creating four tiles per image. Both scores used the same pixels.

The labels describe image categories. They cannot establish defect detection, defect location or performance on new specimens or batches. Exact duplicate checks do not rule out related views. The earlier [ten-class InceptionV3 project](https://github.com/njzneverdie/CNN-Project-SEM-Image-Classification/tree/1acc1e1050417a93a3e704fcab32750673db75d6) used this collection for a different task. No previous SEM weights were reused.

## Reproduce

Run from the project root. The first command audits the supplied results with Python alone. A full CPU replay requires Python 3.12, two public archives (~317 MB) and fresh output paths.

```sh
python3 evidence/check.py evidence/results
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r evidence/requirements.txt
python evidence/fetch.py sem_run/raw
python evidence/run.py sem_run/raw sem_run/replay
python evidence/check.py sem_run/replay
python evidence/check_intervals.py sem_run/replay
python evidence/figure.py sem_run/raw sem_run/replay sem_run/comparison.png
diff -rq evidence/results sem_run/replay
```

With existing v1.0 files, skip the download and substitute the directory containing both class folders for `sem_run/raw`. On the same Apple Silicon Mac, an independent environment reproduced all eight output files byte for byte. Other platforms may differ numerically. [Protocol](evidence/PROTOCOL.md) · [Experiment log, 中文](evidence/LOG.md) · [Verification](evidence/CHECKS.md) · [Per-image scores](evidence/results/scores.csv)

Data and figure inset © Rossella Aversa, Mohammad Hadi Modarres, Stefano Cozzini and Regina Ciancio (2018), [NFFA-EUROPE SEM Dataset](https://b2share.eudat.eu/records/qtq9v-ys023), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The inset is a grayscale center crop, resized and enlarged.
