"""Recompute paired bootstrap intervals using sorted film ranks instead of pair matrices."""
import csv
import json
from pathlib import Path
import sys

import numpy as np


def auc(positive, negative):
    films = np.sort(negative)
    below = np.searchsorted(films, positive, side="left")
    through = np.searchsorted(films, positive, side="right")
    return (below + through).sum() / (2 * len(positive) * len(negative))


def check(directory):
    methods = ["baseline", "ae"]
    rows = list(csv.DictReader((directory / "scores.csv").read_text().splitlines()))
    metrics = json.loads((directory / "metrics.json").read_text())
    groups = [np.array([[float(r[k]) for r in rows if r["label"] == label]
                        for k in methods]) for label in ["porous", "films"]]
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(2000):
        positive, negative = [x[:, rng.choice(x.shape[1], x.shape[1], replace=True)] for x in groups]
        b, a = map(lambda pair: auc(*pair), zip(positive, negative))
        draws.append((b, a, a-b))
    for name, col in zip(methods + ["ae_minus_baseline"], np.array(draws).T):
        interval = np.percentile(col, [2.5, 97.5])
        np.testing.assert_allclose(interval, metrics[name]["ci95"], rtol=0, atol=1e-12)
        print(name, interval.tolist())


if __name__ == "__main__":
    check(Path(sys.argv[1]))
