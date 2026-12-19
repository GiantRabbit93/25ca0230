# python
from math import ceil
# pytorch
from torch.nn import ModuleDict, Sequential, Conv2d, GroupNorm, AdaptiveAvgPool2d, ReLU, GRU, Linear
# 共有
from .Encoder import Encoder
def build(width, height):
    image_features = 1024*ceil(height/32)*ceil(width/32)
    hidden_features = 128
    encoder_features = image_features + hidden_features
    encoder = Encoder(
        vision=Sequential(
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
            GroupNorm(256, 1024)
        ),
        pooling=AdaptiveAvgPool2d((4, 6)),
        recurrent=GRU(1024*4*6, hidden_features, batch_first=True),
    )
    actor = Sequential(
        Linear(encoder_features, 128),
        ReLU(),
        Linear(128, 7)
    )
    critic = Sequential(
        Linear(encoder_features, 128),
        ReLU(),
        Linear(128, 1)
    )
    return ModuleDict(dict(
        encoder=encoder,
        actor=actor,
        critic=critic
    ))
