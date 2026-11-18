# python
from math import ceil
# pytorch
import torch
from torch.nn import ModuleDict, Module, Sequential, Conv2d, GroupNorm, ReLU, Flatten, GRU, Linear
# 共有
from .abstract import AbstractRecurrentEncoder
def build(width, height):
    class Encoder(AbstractRecurrentEncoder, Module):
        image_features = 1024*ceil(height/32)*ceil(width/32)
        hidden_features = 8
        state_features = image_features + hidden_features
        def __init__(self):
            super().__init__()
            self.vision = Sequential(
                # 3->64
                Conv2d(3, 64, 3, 2, 1, groups=1, bias=False),
                GroupNorm(4, 64),
                ReLU(),
                # 64->128
                Conv2d(64, 64, 3, 2, 1, groups=64, bias=False),
                GroupNorm(4, 64),
                ReLU(),
                Conv2d(64, 128, 1, 1, 0, groups=1, bias=False),
                GroupNorm(8, 128),
                ReLU(),
                # 128->256
                Conv2d(128, 128, 3, 2, 1, groups=128, bias=False),
                GroupNorm(8, 128),
                ReLU(),
                Conv2d(128, 256, 1, 1, 0, groups=1, bias=False),
                GroupNorm(16, 256),
                ReLU(),
                # 256->512
                Conv2d(256, 256, 3, 2, 1, groups=256, bias=False),
                GroupNorm(16, 256),
                ReLU(),
                Conv2d(256, 512, 1, 1, 0, groups=1, bias=False),
                GroupNorm(128, 512),
                ReLU(),
                # 512->1024
                Conv2d(512, 512, 3, 2, 1, groups=512, bias=False),
                GroupNorm(128, 512),
                ReLU(),
                Conv2d(512, 1024, 1, 1, 0, groups=1, bias=False),
                GroupNorm(256, 1024),
                Flatten()
            )
            self.recurrent = GRU(self.image_features, self.hidden_features, batch_first=True)
    encoder = Encoder()
    actor = Linear(encoder.state_features, 7)
    critic = Linear(encoder.state_features, 1)
    return ModuleDict(dict(
        encoder=encoder,
        actor=actor,
        critic=critic
    ))
