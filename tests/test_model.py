import torch 
from vision_shift_monitor.model import build_model, embed_and_logits

def test_shapes():
    model = build_model(10).eval()
    x = torch.randn(2,3,32,32)
    emb, logits = embed_and_logits(model,x)
    assert emb.shape == (2, 512)
    assert logits.shape == (2,10)
    assert torch.allclose(logits,model(x),atol=1e-5)