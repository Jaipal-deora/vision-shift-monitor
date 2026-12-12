import csv
from pathlib import Path

import numpy as np
import pandas as pd
import structlog

from vision_shift_monitor.detectors import MMDDetector, MSPDetector, calibrate_threshold
from vision_shift_monitor.features import all_sets, cache_path

log = structlog.get_logger()


def load_set(cfg, tag, name, sev):
    z = np.load(cache_path(cfg, tag, name, sev))
    return z["emb"], z["logits"], z["labels"]


def sample_batches(rng, lo, hi, n_batches, size):
    pool = np.arange(lo, hi)
    return [rng.choice(pool, size=size, replace=False) for _ in range(n_batches)]


def run_detection(cfg: dict, tag: str) -> None:
    dc = cfg["detect"]
    rng = np.random.default_rng(cfg["seed"])
    emb0, log0, y0 = load_set(cfg, tag, "clean", 0)

    ref = slice(0, dc["reference_end"])
    detectors = [
        MSPDetector(emb0[ref], log0[ref]),
        MMDDetector(emb0[ref], log0[ref], n_ref=dc["mmd_ref_subsample"], seed=cfg["seed"]),
    ]
    ref_acc = float((log0[ref].argmax(1) == y0[ref]).mean())

    size, n = dc["batch_size"], dc["n_batches"]
    calib = sample_batches(rng, dc["reference_end"], dc["calib_end"], n, size)
    eval_batches = sample_batches(rng, dc["calib_end"], len(y0), n, size)

    thresholds = {}
    for d in detectors:
        scores = [d.score(emb0[b], log0[b]) for b in calib]
        thresholds[d.name] = calibrate_threshold(scores, dc["alpha"])
    log.info("calibrated", reference_accuracy=round(ref_acc, 4), **{k: round(v, 5) for k, v in thresholds.items()})

    rows = []
    for name, sev in all_sets(cfg):
        emb, lg, y = load_set(cfg, tag, name, sev)
        for bi, b in enumerate(eval_batches):
            acc = float((lg[b].argmax(1) == y[b]).mean())
            row = {"corruption": name, "severity": sev, "batch": bi,
                   "accuracy": acc, "accuracy_drop": ref_acc - acc}
            for d in detectors:
                row[f"{d.name}_score"] = d.score(emb[b], lg[b])
            rows.append(row)
        log.info("scored", corruption=name, severity=sev)

    out = Path(cfg["results_dir"]) / tag
    pd.DataFrame(rows).to_csv(out / "batch_scores.csv", index=False)
    with open(out / "thresholds.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["detector", "alpha", "threshold", "reference_accuracy", "batch_size", "n_batches"])
        for k, v in thresholds.items():
            w.writerow([k, dc["alpha"], v, round(ref_acc, 4), size, n])