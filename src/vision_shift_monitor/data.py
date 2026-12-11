import torch
import torchvision
import torchvision.transforms as T 
from torch.utils.data import DataLoader, Dataset, Subset 

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

def train_transform() -> T.Compose:
    return T.Compose(
        [
            T.RandomCrop(32,padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(MEAN,STD),
        ]
    )

def test_transform() -> T.Compose:
    return T.Compose(
        [
            T.ToTensor(),
            T.Normalize(MEAN,STD),
        ]
    )

def get_cifar10(root:str,train:bool,subset:int|None=None) -> Dataset:
    """CIFAR-10 split. `subset` keeps the first N images (smoke tests only)."""
    tf = train_transform() if train else test_transform()
    ds = torchvision.datasets.CIFAR10(root,train=train,download=True,transform=tf)
    if subset:
        ds = Subset(ds,range(min(subset,len(ds))))
    return None

def make_loader(ds:Dataset, batch_size:int, shuffle:bool,seed:int,num_workers:int=2) -> DataLoader:
    g = torch.Generator().manual_seed(seed) # shuffle order fixed 
    return DataLoader(ds,batch_size=batch_size,suffle=shuffle,generator=g,
                      num_workers=num_workers,pin_memory=torch.cuda.is_available())