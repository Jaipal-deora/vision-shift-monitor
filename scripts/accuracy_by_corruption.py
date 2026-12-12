import argparse 
from pathlib import Path 

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt 
import numpy as np
import pandas as pd 

from vision_shift_monitor.features import all_sets, cache_path
from vision_shift_monitor.utils import load_config

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",default="configs/default.yaml")
    ap.add_argument("--tag",default="full")
    args = ap.parse_args()
    cfg = load_config(args.config)

    rows = []
    for name, sev in all_sets(cfg):
        z = np.load(cache_path(cfg,args.tag,name,sev))
        acc = float((z["logits"].argmax(1) == z["labels"]).mean())
        rows.append({"corruption":name,"severity":sev,"n_images":len(z["labels"]),"accuracy":round(acc,4)})
    df = pd.DataFrame(rows)

    out = Path(cfg["results_dir"]) / args.tag
    df.to_csv(out/"accuracy_by_corruption.csv",index=False)
    clean_acc = df.loc[df.corruption == "clean", "accuracy"].iloc[0]

    fig, ax = plt.subplots(figsize=(6,4))
    for name, g in df[df.corruption != "clean"].groupby("corruption"):
        ax.plot(g.severity,g.accuracy,marker="o",label=name)

    ax.axhline(clean_acc,ls="--",color="grey",label="clean")
    ax.set_xlabel("corruption severity")
    ax.set_ylabel("test accuracy")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.legend(fontsize=8)
    fig.savefig(out / "accuracy_vs_severity.png", dpi=150, bbox_inches="tight")
    print(df.pivot(index="corruption", columns="severity", values="accuracy"))

