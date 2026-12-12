import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from vision_shift_monitor.utils import load_config

DETECTORS = ["msp", "mmd"]
HARM = 0.05  # a batch is "harmful" if accuracy fell by at least 5 points

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--tag", default="full")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(cfg["results_dir"]) / args.tag

    df = pd.read_csv(out / "batch_scores.csv")
    thr = pd.read_csv(out / "thresholds.csv").set_index("detector")["threshold"]
    for d in DETECTORS:
        df[f"{d}_alarm"] = df[f"{d}_score"] > thr[d]

    # 1. Correlation between detector score and true accuracy drop (all batches, then per corruption)
    rows = []
    groups = [("all", df)] + list(df[df.severity > 0].groupby("corruption"))
    for d in DETECTORS:
        for label, g in groups:
            rows.append({"detector": d, "subset": label, "n_batches": len(g),
                         "spearman": spearmanr(g[f"{d}_score"], g.accuracy_drop).statistic,
                         "pearson": pearsonr(g[f"{d}_score"], g.accuracy_drop).statistic})
    corr = pd.DataFrame(rows).round(3)
    corr.to_csv(out / "correlations.csv", index=False)

    # 2. Detection rate per corruption and severity (severity 0 = clean, so its rate is the false-alarm rate)
    alarm_cols = [f"{d}_alarm" for d in DETECTORS]
    rates = df.groupby(["corruption", "severity"])[alarm_cols + ["accuracy"]].mean().reset_index().round(3)
    rates.to_csv(out / "detection_rates.csv", index=False)

    # 3. Harmful vs harmless shift
    shifted = df[df.severity > 0]
    harm_rows = []
    for d in DETECTORS:
        harmful = shifted[shifted.accuracy_drop >= HARM]
        harmless = shifted[shifted.accuracy_drop < HARM]
        harm_rows.append({"detector": d, "harm_threshold": HARM,
                          "n_harmful_batches": len(harmful),
                          "alarm_rate_on_harmful": harmful[f"{d}_alarm"].mean(),
                          "n_harmless_shifted_batches": len(harmless),
                          "alarm_rate_on_harmless_shifted": harmless[f"{d}_alarm"].mean()})
    pd.DataFrame(harm_rows).round(3).to_csv(out / "harmful_shift.csv", index=False)

    # Plot 1: score against accuracy drop
    fig, axes = plt.subplots(1, len(DETECTORS), figsize=(10, 4))
    for ax, d in zip(axes, DETECTORS):
        for name, g in df.groupby("corruption"):
            ax.scatter(g.accuracy_drop, g[f"{d}_score"], s=6, alpha=0.5, label=name)
        ax.axhline(thr[d], ls="--", color="grey")
        rho = corr[(corr.detector == d) & (corr.subset == "all")].spearman.iloc[0]
        ax.set_title(f"{d} (Spearman {rho:.2f})")
        ax.set_xlabel("true accuracy drop of batch")
        ax.set_ylabel("detector score")
    axes[0].legend(fontsize=7, markerscale=2)
    fig.savefig(out / "score_vs_accuracy_drop.png", dpi=150, bbox_inches="tight")

    # Plot 2: detection rate against severity
    fig, axes = plt.subplots(1, len(DETECTORS), figsize=(10, 4), sharey=True)
    for ax, d in zip(axes, DETECTORS):
        for name, g in rates[rates.corruption != "clean"].groupby("corruption"):
            ax.plot(g.severity, g[f"{d}_alarm"], marker="o", label=name)
        ax.axhline(cfg["detect"]["alpha"], ls="--", color="grey")
        ax.set_title(d)
        ax.set_xlabel("severity")
        ax.set_xticks([1, 2, 3, 4, 5])
    axes[0].set_ylabel("detection rate")
    axes[0].legend(fontsize=7)
    fig.savefig(out / "detection_rate_vs_severity.png", dpi=150, bbox_inches="tight")

    print(corr.to_string(index=False))
    print(rates[rates.corruption == "clean"].to_string(index=False))
    print(pd.read_csv(out / "harmful_shift.csv").to_string(index=False))