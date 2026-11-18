# python
from math import ceil
# pytorch
import torch
from torch.nn import ModuleDict, Module, Sequential, Conv2d, GroupNorm, ReLU, Flatten, GRU, Linear
def build(width, height):
    class Encoder(Module):
        state_features = 3*height*width
        def forward(self, image, hidden=None, done=None):
            assert image.ndim == 5
            image = image.div(255)
            image = image.permute(0, 1, 4, 2, 3) # [バッチ、ステップ、高さ、横幅、チャンネル] から [バッチ、ステップ、チャンネル、高さ、横幅] まで
            batches, steps, channels, height, width = image.shape
            feature = image.reshape(batches, steps, -1)
            # feature.shape == [バッチ、ステップ、特徴]
            return feature, None
    encoder = Encoder()
    actor = Linear(encoder.state_features, 7)
    critic = Linear(encoder.state_features, 1)
    return ModuleDict(dict(
        encoder=encoder,
        actor=actor,
        critic=critic
    ))
