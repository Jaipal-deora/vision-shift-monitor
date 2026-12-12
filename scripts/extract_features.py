import argparse
from pathlib import Path

from vision_shift_monitor.features import extract_all 
from vision_shift_monitor.logs import configure_logging
from vision_shift_monitor.utils import load_config

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description="Cache embeddings and logits for clean and corrupted test sets.")
    ap.add_argument("--config",default="configs/default.yaml")
    ap.add_argument("--tag", default="full",help="trained model to use: checkpoints/<tag>_resnet18.pt")
    args = ap.parse_args()
    cfg = load_config(args.config)
    configure_logging(Path(cfg["results_dir"]) / args.tag / "extract.jsonl")
    extract_all(cfg, args.tag)