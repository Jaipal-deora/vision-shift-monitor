import torch 
from vision_shift_monitor.utils import set_seed 

def test_set_reproducible():
    set_seed(1); a = torch.rand(3)
    set_seed(1); b = torch.rand(3)
    assert torch.equal(a,b)