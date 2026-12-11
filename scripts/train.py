import argparse
from pathlib import Path 

from vision_shift_monitor.logs import configure_logging
from vision_shift_monitor.train import fit
from vision_shift_monitor.utils import load_config 

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train ResNet-18 on CIFAR-10.")
    ap.add_argument("--config",default="configs/default.yaml")
    ap.add_argument("--tag", default="full",help="run name; outputs go to results/<tag>/")
    ap.add_argument("--epochs",type=int,default=None,help="override config epochs")
    ap.add_argument("--subset", type=int, default=None,help="use only N training images (smoke test)")
    ap.add_argument("--seed",type=int,default=None,help="override config seed")
    return ap.parse_args()

def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed 
    configure_logging(Path(cfg["results_dir"]) / args.tag / "train.jsonl")
    fit(cfg,tag=args.tag,epochs=args.epochs,subset=args.subset)

if __name__ == "__main__":
    main()