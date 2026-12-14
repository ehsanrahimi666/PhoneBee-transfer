"""Compare the two fine-tuning runs epoch by epoch.

For each of the 21 fine-tuning runs (seven initializations x three folds), the
per-epoch Ultralytics logs (results.csv) of training run 1 (early stopping with
patience 15) and training run 2 (fixed 60 epochs) are compared:

  * learning rates of the three parameter groups at epochs 1-30;
  * number of epochs completed in each run;
  * held-out mAP@0.5 after 30 epochs (run 2 minus run 1), summarized as the
    mean difference, the SD of the differences divided by sqrt(2) (run-to-run SD
    of a single run), and the root-mean-square difference divided by sqrt(2);
  * the same summary at every epoch completed by all runs;
  * the difference after epoch 60 for the runs in which early stopping was not
    triggered in run 1.

The training settings recorded in every run-2 args.yaml are tabulated as well.

Usage:
    python run_comparison.py ORIGINAL_OUTPUTS EXPERIMENT_OUTPUTS RESULTS_DIR

ORIGINAL_OUTPUTS holds the run-1 logs (outputs/original in the repository),
EXPERIMENT_OUTPUTS the run-2 logs and settings (outputs/experiments). Writes
run_comparison_by_run.csv, run_variation_by_epoch.csv, run2_settings.csv and
run_comparison_summary.json to RESULTS_DIR.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CONFIGS = ["coco", "gbif500", "gbif2000", "gbif5000", "ct500", "ct2000", "ct5000"]
FOLDS = [0, 1, 2]
LR_COLUMNS = ["lr/pg0", "lr/pg1", "lr/pg2"]
MAP = "metrics/mAP50(B)"
COMPARISON_EPOCH = 30
SETTINGS = ["epochs", "patience", "batch", "imgsz", "seed", "deterministic", "optimizer", "lr0", "lrf",
            "momentum", "weight_decay", "warmup_epochs", "warmup_momentum", "warmup_bias_lr", "cos_lr",
            "close_mosaic", "mosaic", "mixup", "fliplr", "hsv_h", "hsv_s", "hsv_v", "degrees", "translate",
            "scale", "amp", "rect", "nbs", "workers"]


def run1_log(root, config, fold):
    """Path of the run-1 results.csv of one configuration and fold."""
    if config == "coco":
        return root / f"paper_assets_slim/baseline_runs/fold{fold}/results.csv"
    if config.startswith("ct"):
        return root / f"ct_study_results/ct_study/ft_runs/{config}_fold{fold}/results.csv"
    hits = sorted(glob.glob(str(root / f"{config}_result" / "**" / f"*fold{fold}*" / "results.csv"),
                            recursive=True))
    return Path(hits[0])


def read_log(path):
    log = pd.read_csv(path)
    log.columns = [c.strip() for c in log.columns]
    return log


def summarize(diff):
    """Mean, run-to-run SD of a single run and RMS-based equivalent for run differences."""
    diff = np.asarray(diff, dtype=float)
    return dict(n=int(diff.size), mean_diff=float(diff.mean()),
                sd_single_run=float(diff.std(ddof=1) / np.sqrt(2)),
                rms_single_run=float(np.sqrt(np.mean(diff ** 2)) / np.sqrt(2)),
                median_abs_diff=float(np.median(np.abs(diff))), max_abs_diff=float(np.abs(diff).max()),
                n_positive=int((diff > 0).sum()))


def main(original, experiments, out):
    logs1, logs2, rows, settings = {}, {}, [], []
    for config in CONFIGS:
        for fold in FOLDS:
            a = read_log(run1_log(original, config, fold))
            b = read_log(experiments / "ft_runs" / f"{config}_fold{fold}" / "results.csv")
            logs1[(config, fold)], logs2[(config, fold)] = a, b
            n = COMPARISON_EPOCH
            lr_abs = max(float(np.max(np.abs(a[c].iloc[:n].to_numpy() - b[c].iloc[:n].to_numpy())))
                         for c in LR_COLUMNS)
            rows.append(dict(config=config, fold=fold, epochs_run1=len(a), epochs_run2=len(b),
                             max_abs_lr_difference_epochs_1_30=lr_abs,
                             lr_pg0_epoch1=float(b["lr/pg0"].iloc[0]),
                             lr_pg0_epoch30=float(b["lr/pg0"].iloc[n - 1]),
                             mAP50_epoch30_run1=float(a[MAP].iloc[n - 1]),
                             mAP50_epoch30_run2=float(b[MAP].iloc[n - 1])))
            args = yaml.safe_load(open(experiments / "ft_runs" / f"{config}_fold{fold}" / "args.yaml"))
            settings.append({"run": f"{config}_fold{fold}", **{k: args.get(k) for k in SETTINGS}})

    by_run = pd.DataFrame(rows)
    by_run["difference_run2_minus_run1"] = by_run["mAP50_epoch30_run2"] - by_run["mAP50_epoch30_run1"]
    settings = pd.DataFrame(settings)

    shortest = int(by_run["epochs_run1"].min())
    by_epoch = []
    for epoch in range(1, shortest + 1):
        diff = [logs2[key][MAP].iloc[epoch - 1] - logs1[key][MAP].iloc[epoch - 1] for key in logs1]
        by_epoch.append(dict(epoch=epoch, **summarize(diff)))
    by_epoch = pd.DataFrame(by_epoch)

    complete = [key for key in logs1 if len(logs1[key]) == 60]
    diff60 = [logs2[key][MAP].iloc[59] - logs1[key][MAP].iloc[59] for key in complete]
    diff30_complete = [logs2[key][MAP].iloc[COMPARISON_EPOCH - 1] - logs1[key][MAP].iloc[COMPARISON_EPOCH - 1]
                       for key in complete]
    window = by_epoch[(by_epoch["epoch"] >= 21) & (by_epoch["epoch"] <= shortest)]
    varying = [k for k in SETTINGS if settings[k].astype(str).nunique() > 1]

    summary = dict(
        n_runs=len(by_run),
        max_abs_lr_difference_epochs_1_30=float(by_run["max_abs_lr_difference_epochs_1_30"].max()),
        epochs_completed_run1_min=shortest, epochs_completed_run1_max=int(by_run["epochs_run1"].max()),
        epochs_completed_run2=sorted(set(by_run["epochs_run2"].tolist())),
        run2_settings_identical_across_runs=not varying, run2_settings_varying=varying,
        run2_settings=settings.iloc[0].drop("run").to_dict(),
        epoch30=summarize(by_run["difference_run2_minus_run1"]),
        epochs_21_to_shortest=dict(
            first_epoch=21, last_epoch=shortest,
            mean_diff_min=float(window["mean_diff"].min()), mean_diff_max=float(window["mean_diff"].max()),
            sd_single_run_min=float(window["sd_single_run"].min()),
            sd_single_run_max=float(window["sd_single_run"].max()),
            sd_single_run_median=float(window["sd_single_run"].median())),
        epoch60_runs_without_early_stop=dict(runs=[f"{c}_fold{k}" for c, k in complete],
                                            epoch60=summarize(diff60), epoch30=summarize(diff30_complete)),
    )
    out.mkdir(parents=True, exist_ok=True)
    by_run.to_csv(out / "run_comparison_by_run.csv", index=False)
    by_epoch.to_csv(out / "run_variation_by_epoch.csv", index=False)
    settings.to_csv(out / "run2_settings.csv", index=False)
    (out / "run_comparison_summary.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
