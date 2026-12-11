import csv 
import time
from pathlib import Path

import structlog
import torch
import torch.nn as nn
from tqdm import tqdm

from vision_shift_monitor.data import get_cifar10, make_loader
from vision_shift_monitor.model import build_model
from vision_shift_monitor.utils import get_device, set_seed 

log = structlog.get_logger()

@torch.no_grad()
def evaluate(model,loader,device):
    model.eval()
    correct = total = 0
    for x,y in loader:
        x,y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return correct / total, total 

def fit(cfg:dict, tag:str, epochs:int|None=None, subset:int|None=None) -> dict:
    tc = cfg["train"]
    epochs = epochs or tc["epochs"]
    seed = cfg["seed"]
    set_seed(seed)
    device = get_device()

    train_set = get_cifar10(cfg["data_dir"],train=True,subset=subset)
    test_set = get_cifar10(cfg["data_dir"],train=False)
    train_loader = make_loader(train_set,tc["batch_size"],shuffle=True,seed=seed)
    test_loader = make_loader(test_set,500,shuffle=False,seed=seed)

    model = build_model(cfg["model"]["num_classes"]).to(device)
    opt = torch.optim.SGD(model.parameters(),lr=tc["lr"],momentum=tc["momentum"],
                          weight_decay=tc["weight_decay"],nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=tc["lr"],epochs=epochs,steps_per_epoch=len(train_loader)
    )
    loss_fn = nn.CrossEntropyLoss()

    log.info("train_start",tag=tag, device=device.type, epochs=epochs, seed=seed,
             train_images=len(train_set),test_images=len(test_set),
             batch_size=tc["batch_size"],max_lr=tc["lr"])

    t0 = time.time()
    for ep in range(1,epochs+1):
        t_ep = time.time()
        model.train()
        running = 0.0
        for x,y in tqdm(train_loader,desc=f"epoch {ep}/{epochs}",leave=False):
            x, y = x.to(device),y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x),y)
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item() * y.numel()

        acc, _ = evaluate(model,test_loader,device)
        log.info("epoch",epoch=ep,train_loss=round(running/len(train_set),4),
                 test_acc=round(acc,4), lr=round(sched.get_last_lr()[0],5),
                 seconds=round(time.time()-t_ep,1))

    acc, n_test = evaluate(model,test_loader,device)
    seconds = round(time.time() - t0)

    ckpt = Path(cfg["checkpoint_dir"]) / f"{tag}_resnet18.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt)

    out_dir = Path(cfg["results_dir"]) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    row = {"tag":tag, "seed":seed, "epochs":epochs,"train_images":len(train_set),
           "test_images":len(test_set),"device":device.type,"train_seconds":seconds,
           "clean_test_accuracy":round(acc,4)}
    with open(out_dir/"clean_accuracy.csv","w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    log.info('train_done',checkpoint=str(ckpt),**row)
    return row 
