# python
from math import ceil
# pytorch
from torch.nn import ModuleDict, Sequential, Flatten, Conv2d, GroupNorm, AdaptiveAvgPool2d, ReLU, GRU, Linear
# 共有
from .Encoder import Encoder
def build(width, height):
    image_features = 128
    hidden_features = 128
    encoder_features = image_features + hidden_features
    encoder = Encoder(
        vision=Sequential(
            # 3->8
            Conv2d(3, 8, 3, 2, 1, groups=1, bias=False),
            GroupNorm(2, 8),
            ReLU(),
            # 8->16
            Conv2d(8, 8, 3, 2, 1, groups=8, bias=False),
            GroupNorm(2, 8),
            ReLU(),
            Conv2d(8, 16, 1, 1, 0, groups=1, bias=False),
            GroupNorm(8, 16),
            ReLU(),
            # 16->32
            Conv2d(16, 16, 3, 2, 1, groups=16, bias=False),
            GroupNorm(8, 16),
            ReLU(),
            Conv2d(16, 32, 1, 1, 0, groups=1, bias=False),
            GroupNorm(8, 32),
            ReLU(),
            # 32->64
            Conv2d(32, 32, 3, 2, 1, groups=32, bias=False),
            GroupNorm(8, 32),
            ReLU(),
            Conv2d(32, 64, 1, 1, 0, groups=1, bias=False),
            GroupNorm(16, 64),
            ReLU(),
            # 64->128
            Conv2d(64, 64, 3, 2, 1, groups=64, bias=False),
            GroupNorm(16, 64),
            ReLU(),
            Conv2d(64, 128, 1, 1, 0, groups=1, bias=False),
            GroupNorm(32, 128),
            AdaptiveAvgPool2d((4, 6)),
            Flatten(),
            Linear(128*4*6, 128),
            ReLU(),
            Linear(128, 128)
        ),
        pooling=None,
        recurrent=GRU(image_features, hidden_features, batch_first=True),
    )
    actor = Linear(encoder_features, 7)
    critic = Linear(encoder_features, 1)
    return ModuleDict(dict(
        encoder=encoder,
        actor=actor,
        critic=critic
    ))
