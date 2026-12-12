from pathlib import Path 

import numpy as np
import structlog
import torch
from tqdm import tqdm

from vision_shift_monitor.cifar10c import load_clean, load_corruption, to_tensor
from vision_shift_monitor.model import build_model, embed_and_logits
from vision_shift_monitor.utils import get_device

log = structlog.get_logger()

def all_sets(cfg:dict):
    c = cfg["cifar10c"]
    return [("clean", 0)] + [(name, s) for name in c["corruptions"] for s in c["severities"]]

def cache_path(cfg:dict, tag:str, name:str, severity:int) -> Path:
    return Path(cfg["data_dir"]) / "cache" / tag / f"{name}_s{severity}.npz"

def extract(model,images_uint8,device,batch_size):
    model.eval()
    embs, logits = [],[]
    for i in range(0,len(images_uint8),batch_size):
        x = to_tensor(images_uint8[i:i+batch_size]).to(device)
        e,  l = embed_and_logits(model,x)
        embs.append(e.cpu().numpy())
        logits.append(l.cpu().numpy())
    return np.concatenate(embs), np.concatenate(logits)

def extract_all(cfg:dict,tag:str) -> None:
    device = get_device()
    model = build_model(cfg["model"]["num_classes"])
    ckpt = Path(cfg["checkpoint_dir"]) / f"{tag}_resnet18.pt"
    model.load_state_dict(torch.load(ckpt,map_location="cpu"))
    model.to(device).eval()

    clean_x, clean_y = load_clean(cfg["data_dir"])
    for name, sev in tqdm(all_sets(cfg),desc="sets"):
        path = cache_path(cfg,tag,name,sev)
        if path.exists():
            continue
        if name == "clean":
            x,y = clean_x, clean_y
        else:
            x,y = load_corruption(cfg["data_dir"],name,sev)
            assert (y == clean_y).all(), "CIFAR-10-C labels do not match the clean test labels"
        emb, logits = extract(model,x,device,cfg["eval"]["batch_size"])
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez(path,emb=emb,logits=logits,labels=y)
        log.info("cached", corruption=name, severity=sev,
                 accuracy=round(float((logits.argmax(1) == y).mean()), 4))
