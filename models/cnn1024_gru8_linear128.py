# python
from math import ceil
# pytorch
from torch.nn import ModuleDict, Sequential, Conv2d, GroupNorm, ReLU, GRU, Linear
# 共有
from .Encoder import Encoder
def build(width, height):
    image_features = 1024*ceil(height/32)*ceil(width/32)
    hidden_features = 8
    encoder_features = image_features + hidden_features
    encoder = Encoder(
        vision=Sequential(
            # 3->64
            Conv2d(3, 64, 3, 2, 1, groups=1, bias=False),
            GroupNorm(16, 64),
            ReLU(),
            # 64->128
            Conv2d(64, 128, 3, 2, 1, groups=1, bias=False),
            GroupNorm(32, 128),
            ReLU(),
            # 128->256
            Conv2d(128, 256, 3, 2, 1, groups=1, bias=False),
            GroupNorm(64, 256),
            ReLU(),
            # 256->512
            Conv2d(256, 512, 3, 2, 1, groups=1, bias=False),
            GroupNorm(128, 512),
            ReLU(),
            # 512->1024
            Conv2d(512, 1024, 3, 2, 1, groups=1, bias=False),
            GroupNorm(256, 1024)
        ),
        pooling=None,
        recurrent=GRU(image_features, hidden_features, batch_first=True)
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
