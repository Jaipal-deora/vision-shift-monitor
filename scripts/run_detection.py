import argparse
from pathlib import Path

from vision_shift_monitor.experiment import run_detection
from vision_shift_monitor.logs import configure_logging
from vision_shift_monitor.utils import load_config

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Score batches with each drift detector.")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--tag", default="full")
    args = ap.parse_args()
    cfg = load_config(args.config)
    configure_logging(Path(cfg["results_dir"]) / args.tag / "detect.jsonl")
    run_detection(cfg, args.tag)