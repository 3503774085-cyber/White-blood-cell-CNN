import torch
import torch.nn as nn
from torchvision import models

def get_resnet18(num_classes=4):
    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    in_feat = net.fc.in_features
    net.fc = nn.Linear(in_feat, num_classes)
    return net

if __name__ == "__main__":
    m = get_resnet18(4)
    print(m)