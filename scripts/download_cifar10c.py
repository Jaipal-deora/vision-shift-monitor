from vision_shift_monitor.cifar10c import download 
from vision_shift_monitor.utils import load_config

if __name__ == "__main__":
    cfg = load_config()
    print("CIFAR-10-C at", download(cfg["cifar10c"]["url"], cfg["data_dir"]))
