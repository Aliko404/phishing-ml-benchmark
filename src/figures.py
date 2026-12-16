import pandas as pd, numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import argparse


def generate(out, dest):
    dest.mkdir(exist_ok=True, parents=True)
    g = pd.read_csv(out / "grid.csv")
    cv = pd.read_csv(out / "folds.csv")
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )

    def save(fig, name):
        fig.tight_layout(pad=0.35)
        fig.savefig(dest / (name + ".pdf"), metadata={"CreationDate": None})
        plt.close(fig)

    with open(dest / "rows.tex", "w") as f:
        for a in g.sort_values(["model", "rep"]).itertuples():
            fields = [
                a.model,
                a.rep,
                str(a.h),
                *[f"{v:.3f}" for v in (a.acc, a.precision, a.recall, a.fpr)],
                f"{a.f1:.3f} $\\pm$ {a.f1_sd:.3f}",
                f"{1000*a.ms_sample:.2f}",
                "Y" if a.recall_pass else "N",
            ]
            print(" & ".join(fields) + r"\\", file=f)
    fig, ax = plt.subplots(figsize=(3.45, 2.42))
    for i, (name, d) in enumerate(
        cv[(cv.h == 0) & (cv.rep != "FI") & (cv.rep != "PCA")].groupby("model")
    ):
        m = (
            d.groupby("rep")
            .f1.mean()
            .loc[["MI3", "MI5", "MI10", "MI15", "MI20", "All"]]
        )

        ax.plot([3, 5, 10, 15, 20, 30], m, marker="os^Dvx+"[i], ms=4, lw=1, label=name)
    ax.set(
        xticks=[3, 5, 10, 15, 20, 30],
        xlabel="Number of attributes",
        ylabel="Mean validation F1",
    )
    ax.legend(ncol=4, loc="lower right", fontsize=6.5, columnspacing=0.6)
    save(fig, "budget")
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    best = 0
    for a in g.sort_values("ms_sample").itertuples():
        good = a.f1 > best

        best = max(best, a.f1)
        ax.errorbar(
            a.ms_sample * 1000,
            a.f1,
            yerr=a.f1_sd,
            fmt="o" if good else ".",
            color="#ab390b" if good else "#206697",
            ms=4,
            capsize=1.6,
            elinewidth=0.7,
        )
    ax.set(
        xscale="log",
        xlabel="Median microseconds per row (batch of 256)",
        ylabel="Validation F1",
    )
    save(fig, "frontier")
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    tim = pd.read_csv(out / "timing.csv")
    for i, (name, d) in enumerate(tim[tim.rep == "All"].groupby("model")):
        ax.errorbar(
            d.batch,
            d["median"],
            yerr=[d["median"] - d.median_lo, d.median_hi - d["median"]],
            marker="os^Dvx+"[i],
            ms=4,
            lw=1,
            label=name,
        )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Rows per call",
        ylabel="Median ms per call",
        xticks=[1, 16, 256],
        xticklabels=["1", "16", "256"],
    )
    ax.legend(ncol=1, fontsize=6.5, loc="center left", bbox_to_anchor=(1, 0.5))
    save(fig, "scale")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Rebuild paper figures from a saved run"
    )
    parser.add_argument("--input", type=Path, default=Path("reports/reference"))
    parser.add_argument("--output", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    generate(args.input, args.output)
