import tarfile
import urllib.request 
from pathlib import Path

import numpy as np
import torch
import torchvision

from vision_shift_monitor.data import MEAN, STD

N_PER_SEVERITY = 10_000

def download(url:str,root:str) -> Path:
    root = Path(root)
    root.mkdir(parents=True,exist_ok=True)
    target = root / "CIFAR-10-C"
    if (target / "labels.npy").exists():
        return target 
    tar_path = root / "CIFAR-10-C.tar"
    if not tar_path.exists():
        part = tar_path.with_suffix(".part")
        urllib.request.urlretrieve(url,part)
        part.rename(tar_path)
    with tarfile.open(tar_path) as tf:
        tf.extractall(root,filter="data")
    return target

def load_corruption(root:str, name:str, severity:int):
    """Return (uint8 images N x 32 x 32 x 3, labels) for one corruption and severity (1-5)."""
    base = Path(root) / "CIFAR-10-C"
    lo, hi = (severity-1) * N_PER_SEVERITY, severity * N_PER_SEVERITY
    images = np.load(base / f"{name}.npy",mmap_mode="r")[lo:hi]
    labels = np.load(base / "labels.npy")[lo:hi]
    return np.array(images), labels 

def load_clean(root:str):
    ds = torchvision.datasets.CIFAR10(root,train=False,download=True)
    return ds.data, np.array(ds.targets)

def to_tensor(images_uint8:np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(images_uint8).float().div(255).permute(0,3,1,2)
    mean = torch.tensor(MEAN).view(1,3,1,1)
    std = torch.tensor(STD).view(1,3,1,1)
    return (x-mean)/std