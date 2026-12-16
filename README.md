# Phishing website classification on Linux

Compare seven classifiers on the UCI Phishing Websites dataset. The benchmark checks for repeated feature vectors, selects a model on training folds and measures prediction time on one host. All inputs are local. The program does not visit websites.

## Run the benchmark

Use Python 3.13 on Linux. Run from the repository root.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-study.txt
python -m unittest discover -s tests -v
./run_dataset.sh
```

Each run builds the paper figures (budget, frontier and scale) as vector PDFs plus the validation table in `figures/` inside the run directory. To reproduce the paper using the archived timings, run `python -m src.figures` and copy the four files from `results/figures/` to the LaTeX source folder. Fresh timings vary with host load.

The default output is `results/study/`. Each execution needs an empty destination. To repeat with fewer training workers, run `./run_dataset.sh --workers 2 --output results/second`. The equivalent Python entry point is `python -m src.main`. The included input is checked against its SHA-256 manifest before training.

For Docker, run `docker build -t phishing-benchmark .` followed by `docker run --rm -v "$PWD/results:/app/results" phishing-benchmark`. Use a fresh output directory if you already ran the native version.

## Reference results

[Held-out metrics and 95% intervals](reports/reference/holdout.csv) · [28 validation configurations](reports/reference/grid.csv) · [Prediction timings](reports/reference/timing.csv) · [Linux host](reports/reference/host.json)

| Model, all 30 attributes | Accuracy | Phishing F1 | Recall | Missed phishing | False alarms |
|---|---:|---:|---:|---:|---:|
| Random forest | 95.40% | 0.9553 | 0.9515 | 43 | 36 |
| Logistic regression | 91.44% | 0.9167 | 0.9121 | 78 | 69 |
| Decision tree | 93.24% | 0.9343 | 0.9301 | 62 | 54 |

The forest had the highest mean validation F1 (0.9627). On the reserved 1,717 patterns its F1 interval was 0.9449–0.9646. The test comparison includes the selected model and two fixed references. The close validation scores of the forest and gradient boosting do not establish a statistically significant difference.

## Evaluation protocol

1. **Audit overlap.** Of 11,055 source rows, 2,041 of the original 3,317 test rows have feature matches in training. Group by all 30 features. Exclude 64 conflicting groups and keep one record per consistent vector. The resulting 5,721 patterns include 2,955 phishing cases. Each pattern receives equal weight. Results apply to unambiguous patterns and cannot establish performance on unseen domains or future attacks.
2. **Split and select.** Reserve 30% using stratification and seed 42. On the remaining 4,004 rows, use three shuffled stratified folds. Fit standardization, discrete mutual information (MI), 50-tree importance (FI) and PCA within each training fold. Compare all attributes, MI5, FI5 and PCA5. Standardization treats the discrete codes as ordered, an approximation for categorical inputs.
3. **Tune.** Setting h indexes the two options below, starting at zero. Select by mean phishing F1, keeping the first option on ties. A separate sensitivity analysis uses h=0 for MI budgets 3, 5, 10, 15, 20 and all 30 inputs. The extra budgets never enter selection.
4. **Evaluate.** Refit on development data. Compute accuracy, precision, recall, FPR, F1, ROC AUC and error counts. Resample 2,000 times for conditional percentile intervals on the first five measures. Compare paired errors with exact two-sided McNemar tests and Bonferroni correction.
5. **Time prediction.** Randomize 28 pipelines × 3 batch sizes (1, 16, 256) each round. Run 25 warm-ups and 100 measured rounds. Include transformation and prediction, excluding data acquisition and training. Summarize median and p95 in milliseconds per call with 2,000 bootstrap resamples. Abort on errors. Timings depend on the machine and system load.

| Model | Fixed | h=0 | h=1 |
|---|---|---|---|
| LR | L2, 1,000 iterations max | C=1 | C=10 |
| DT | Gini | depth 10 | unrestricted |
| RF | 100 trees | sqrt features | half of features |
| SVM | RBF, gamma=scale | C=1 | C=10 |
| KNN | brute force, Euclidean, uniform | 3 neighbors | 9 neighbors |
| GB | 100 trees, rate 0.1 | depth 3 | depth 5 |
| ADA | 50 stumps | rate 1 | rate 0.5 |

## Inspect the run

- [Audit](reports/reference/audit.json) and [split](reports/reference/split.csv) use zero-based input indices. Test indices in file order align with [predictions](reports/reference/predictions.csv). See [paired comparisons](reports/reference/paired.csv).
- [Fold scores](reports/reference/folds.csv) cover 252 fits. [Feature rankings](reports/reference/features.csv) use the full development partition. [Validation intervals](reports/reference/validation_intervals.csv) condition on fold predictions using multinomial resampling of confusion cells. They omit tuning and retraining variability.
- The grid flags mean recall below 0.90 or median time above 5 ms per row at batch 256. These descriptive checks use unrounded values. Two LR variants have recall 0.899901. All variants pass the batch timing check.
- [Raw timings](reports/reference/calls.csv) include negative warm-up round numbers. Batch throughput does not measure single-call latency or HTTP performance.

## Data and compatibility

R. Mohammad, F. Thabtah and L. McCluskey, [Phishing Websites, UCI 327](https://doi.org/10.24432/C51W2X), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The CSV uses normalized headers and maps −1 to phishing (1) and +1 to legitimate (0). See the [provenance manifest](data/external/uci327_provenance.json).

The historical paper, notebook, methodology card, earlier figures and results.csv describe the original row-level split or two-model telemetry. They are retained for comparison. Install `requirements.txt` for those tools. The previous commands remain available through `python -m src.main --config configs/config.yaml` and `./run_legacy_telemetry.sh`. The revised study uses the fixed protocol in [src/study.py](src/study.py).
