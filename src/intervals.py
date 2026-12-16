"""Conditional validation intervals. Resample the four confusion cells within each fold."""

import numpy as np
import pandas as pd


def intervals(out):
    rng = np.random.default_rng(42)
    keys = ["model", "rep", "h"]
    cv = pd.read_csv(out / "folds.csv")
    grid = pd.read_csv(out / "grid.csv")
    rows = []
    for key, d in cv.merge(grid[keys], on=keys).groupby(keys):
        assert len(d) == 3
        vals = []
        for counts in d[["tn", "fp", "fn", "tp"]].to_numpy():
            n = counts.sum()
            tn, fp, fn, tp = rng.multinomial(n, counts / n, size=2000).T
            vals.append(
                [
                    (tn + tp) / n,
                    tp / (tp + fp),
                    tp / (tp + fn),
                    2 * tp / (2 * tp + fn + fp),
                    fp / (fp + tn),
                ]
            )
        row = dict(zip(keys, key))
        for metric, v in zip(
            ["acc", "precision", "recall", "f1", "fpr"], np.mean(vals, axis=0)
        ):
            row[metric + "_lo"], row[metric + "_hi"] = np.quantile(v, [0.025, 0.975])
        rows.append(row)
    grid.merge(pd.DataFrame(rows), on=keys).to_csv(
        out / "validation_intervals.csv", index=False
    )
