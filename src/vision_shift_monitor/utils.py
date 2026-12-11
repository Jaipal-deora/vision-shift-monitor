import random
import numpy as np
import torch
import yaml

def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_config(path:str = "configs/default.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)