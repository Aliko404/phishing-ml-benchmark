"""Run the fixed UCI 327 protocol on Linux. No model selection uses hold-out scores."""

import argparse
import os

for key in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[key] = "1"
from sklearn.base import clone
import numpy as np
import pandas as pd
import sklearn
import platform
import time
import json
import hashlib
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, roc_auc_score
from scipy.stats import binomtest
from joblib import Parallel, delayed

models = dict(
    LR=[LogisticRegression(C=c, max_iter=1000) for c in (1, 10)],
    DT=[DecisionTreeClassifier(max_depth=d, random_state=42) for d in (10, None)],
    RF=[
        RandomForestClassifier(n_estimators=100, max_features=f, random_state=42)
        for f in ("sqrt", 0.5)
    ],
    SVM=[SVC(C=c) for c in (1, 10)],
    KNN=[KNeighborsClassifier(n_neighbors=k, algorithm="brute") for k in (3, 9)],
    GB=[GradientBoostingClassifier(max_depth=d, random_state=42) for d in (3, 5)],
    ADA=[AdaBoostClassifier(learning_rate=c, random_state=42) for c in (1.0, 0.5)],
)
reps = ["All", "MI5", "FI", "PCA"]
keys = ["model", "rep", "h"]
metrics = ["acc", "precision", "recall", "f1", "fpr", "auc"]


def split(d):
    return train_test_split(d.index, test_size=0.3, stratify=d.label, random_state=42)


def partition(data):
    X = data.drop(columns="label")
    groups = X.groupby(list(X)).ngroup()
    clean = data[data.groupby(groups).label.transform("nunique") == 1].drop_duplicates()
    a, b = split(data)
    train, test = split(clean)

    if set(groups[train]) & set(groups[test]):
        raise ValueError("Feature overlap after filtering")
    audit = dict(
        rows=len(data),
        distinct=int(groups.nunique()),
        conflicting=int(groups.nunique() - len(clean)),
        overlap_rows=int(groups[b].isin(groups[a]).sum()),
        train=len(train),
        test=len(test),
        test_positive=int(data.label[test].sum()),
    )
    return train, test, audit


def prepare(x, y, i):
    s = StandardScaler().fit(x[i])
    mi = mutual_info_classif(x[i], y[i], discrete_features=True, random_state=42)
    imp = (
        RandomForestClassifier(n_estimators=50, random_state=42)
        .fit(x[i], y[i])
        .feature_importances_
    )
    p = PCA(5, random_state=42).fit(s.transform(x[i]))
    return s, np.argsort(-mi, kind="stable"), np.argsort(-imp, kind="stable"), p


def transform(pre, r, z):
    s, m, f, p = pre
    v = s.transform(z)
    if r == "All":
        return v
    if r == "PCA":
        return p.transform(v)
    return v[:, f[:5] if r == "FI" else m[: int(r[2:])]]


def scores(y, t):
    tn, fp, fn, tp = confusion_matrix(y, t, labels=[0, 1]).ravel()
    return dict(
        acc=(tn + tp) / len(y),
        precision=tp / max(1, tp + fp),
        recall=tp / (tp + fn),
        f1=2 * tp / (2 * tp + fp + fn),
        fpr=fp / (fp + tn),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
    )


def auc(model, z, t):
    v = (
        model.decision_function(z)
        if hasattr(model, "decision_function")
        else model.predict_proba(z)[:, 1]
    )
    return roc_auc_score(t, v)


def cvjob(x, y, i, j, pre, r, name, h, fold):
    model = clone(models[name][h]).fit(transform(pre, r, x[i]), y[i])
    z = transform(pre, r, x[j])
    pred = model.predict(z)
    return dict(
        model=name, rep=r, h=h, fold=fold, **scores(y[j], pred), auc=auc(model, z, y[j])
    )


def select_grid(cv):
    agg = (
        cv.groupby(keys)[metrics]
        .mean()
        .join(cv.groupby(keys)[metrics].std().add_suffix("_sd"))
        .reset_index()
    )
    grid = (
        agg[agg.rep.isin(reps)]
        .sort_values("f1", ascending=False, kind="stable")
        .drop_duplicates(keys[:2])
        .copy()
    )
    return grid


def validate(x, y, train, out, workers):
    folds = [
        (train[i], train[j], prepare(x, y, train[i]))
        for i, j in StratifiedKFold(3, shuffle=True, random_state=42).split(
            train, y[train]
        )
    ]
    cv = pd.DataFrame(
        Parallel(n_jobs=workers, verbose=5)(
            delayed(cvjob)(x, y, i, j, pre, r, n, h, k)
            for k, (i, j, pre) in enumerate(folds)
            for r in reps + ["MI3", "MI10", "MI15", "MI20"]
            for n in models
            for h in range(2 if r in reps else 1)
        )
    )
    cv.to_csv(out / "folds.csv", index=False)
    return select_grid(cv)


def evaluate(x, y, train, test, grid, pre, out, rng):

    winner = grid.iloc[0]
    selected = winner.model + "_" + winner.rep
    refs = [name for name in ("LR_All", "DT_All") if name != selected]
    resamples = rng.integers(len(test), size=(2000, len(test)))
    predictions = {"label": y[test]}
    final = []
    trained = {}
    for row in grid.itertuples():
        n, r, h = row.model, row.rep, row.h
        model = clone(models[n][h]).fit(transform(pre, r, x[train]), y[train])
        trained[n, r] = model
        if row.Index != grid.index[0] and not (r == "All" and n in ["LR", "DT"]):
            continue
        z = transform(pre, r, x[test])
        t = y[test]
        pred = model.predict(z)
        predictions[n + "_" + r] = pred
        result = dict(model=n, rep=r, **scores(t, pred), auc=auc(model, z, t))
        yt = t[resamples]
        pt = pred[resamples]
        tp = (yt * pt).sum(1)
        fp = pt.sum(1) - tp
        fn = yt.sum(1) - tp
        for key, v in zip(
            metrics[:5],
            [
                1 - (fp + fn) / len(t),
                tp / (tp + fp),
                tp / (tp + fn),
                2 * tp / (2 * tp + fp + fn),
                fp / (len(t) - yt.sum(1)),
            ],
        ):
            result[key + "_lo"], result[key + "_hi"] = np.quantile(v, [0.025, 0.975])
        final.append(result)
    pd.DataFrame(final).to_csv(out / "holdout.csv", index=False)
    pd.DataFrame(predictions).to_csv(out / "predictions.csv", index=False)
    pairs = []

    for n in refs:
        u = predictions[selected] == y[test]
        v = predictions[n] == y[test]
        win = int(sum(u & ~v))
        loss = int(sum(v & ~u))
        p = binomtest(win, win + loss).pvalue if win + loss else 1.0
        pairs.append([selected, n, win, loss, min(1, len(refs) * p)])
    pd.DataFrame(
        pairs,
        columns=[
            "selected",
            "vs",
            "selected_only_correct",
            "other_only_correct",
            "bonferroni_p",
        ],
    ).to_csv(out / "paired.csv", index=False)
    return trained


def measure(x, train, trained, pre, grid, out, rng):
    jobs = [(n, r, b) for n, r in trained for b in (1, 16, 256)]
    logs = []
    for step in range(-25, 100):
        rng.shuffle(jobs)
        sample = x[rng.choice(train, 256, replace=False)]
        for n, r, b in jobs:
            m = trained[n, r]
            batch = sample[:b]
            start = time.perf_counter_ns()
            m.predict(transform(pre, r, batch))
            logs.append([step, n, r, b, (time.perf_counter_ns() - start) / 1e6])
    log = pd.DataFrame(logs, columns=["round", "model", "rep", "batch", "ms"])
    log.to_csv(out / "calls.csv", index=False)
    timings = []
    for (n, r, b), d in log[log["round"] >= 0].groupby(["model", "rep", "batch"]):
        v = d.ms.to_numpy()
        row = dict(model=n, rep=r, batch=b, failures=0, calls=len(v))
        boot = rng.choice(v, (2000, len(v)))
        for name, q in [("median", 0.5), ("p95", 0.95)]:
            row[name] = np.quantile(v, q)
            row[name + "_lo"], row[name + "_hi"] = np.quantile(
                np.quantile(boot, q, axis=1), [0.025, 0.975]
            )
        timings.append(row)
    tim = pd.DataFrame(timings)
    tim.to_csv(out / "timing.csv", index=False)
    grid = grid.merge(tim[tim.batch == 256][["model", "rep", "median"]], on=keys[:2])
    grid["ms_sample"] = grid.pop("median") / 256
    grid["recall_pass"] = grid.recall >= 0.9
    grid["time_pass"] = grid.ms_sample <= 5
    grid.to_csv(out / "grid.csv", index=False)


def metadata(path, out):
    meta = dict(
        cpu=next(
            (line.partition(":")[2].strip()
             for line in Path("/proc/cpuinfo").read_text().splitlines()
             if line.startswith("model name")),
            platform.machine(),
        ),
        cores=os.cpu_count(),
        ram=Path("/proc/meminfo").read_text().splitlines()[0].strip(),
        os=platform.platform(),
        python=platform.python_version(),
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    (out / "host.json").write_text(json.dumps(meta, indent=2))


def main():
    from .intervals import intervals

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/study"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    out = args.output
    path = Path("data/external/uci327_phishing_websites.csv")
    expected = json.loads(path.with_name("uci327_provenance.json").read_text())[
        "dataset_csv_sha256"
    ]
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        parser.error(
            "UCI CSV missing or checksum mismatch. Restore the input or run python -m src.download_uci"
        )
    if out.exists() and any(out.iterdir()):
        parser.error(
            "Output directory is not empty. Choose a fresh path with --output."
        )
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(path)
    train, test, audit = partition(data)
    print(audit, flush=True)
    (out / "audit.json").write_text(json.dumps(audit, indent=2))
    metadata(path, out)
    X = data.drop(columns="label")
    pd.DataFrame(
        {"row": [*train, *test], "split": ["train"] * len(train) + ["test"] * len(test)}
    ).to_csv(out / "split.csv", index=False)
    x = X.to_numpy()
    y = data.label.to_numpy()

    grid = validate(x, y, train, out, args.workers)
    pre = prepare(x, y, train)
    print(grid[keys + ["f1", "recall"]].to_string(index=False), flush=True)
    pd.DataFrame({"MI": X.columns[pre[1]], "FI": X.columns[pre[2]]}).to_csv(
        out / "features.csv", index=False
    )
    rng = np.random.default_rng(42)

    trained = evaluate(x, y, train, test, grid, pre, out, rng)
    measure(x, train, trained, pre, grid, out, rng)
    intervals(out)
    from .figures import generate
    generate(out, out / "figures")
    print(pd.read_csv(out / "holdout.csv")[["model", "rep", "f1", "acc", "recall"]])
    print("Saved results to", out)


if __name__ == "__main__":
    main()
