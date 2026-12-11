import torch 
import torch.nn as nn 
import torchvision 

def build_model(num_classes:int=10) -> nn.Module:
    m = torchvision.models.resnet18(weights=None,num_classes=num_classes)
    m.conv1 = nn.Conv2d(3,64,kernel_size=3,stride=1,padding=1,bias=False)
    m.maxpool = nn.Identity()
    return m 

@torch.no_grad()
def embed_and_logits(model:nn.Module, x:torch.Tensor):
    """Return (penultimate-layer embedding, logits). Call model.eval() first."""
    m = model
    h = m.relu(m.bn1(m.conv1(x)))
    h = m.layer4(m.layer3(m.layer2(m.layer1(h))))
    emb = torch.flatten(m.avgpool(h),1)
    return emb, m.fc(emb)
