# python
from math import ceil
# pytorch
from torch import cat
from torch.nn import ModuleDict, Module, Sequential, Conv2d, GroupNorm, ReLU, GRU, Linear
from torch.nn.functional import adaptive_avg_pool2d
# 共有
from .abstract import AbstractRecurrentEncoder
def build(width, height):
    class Encoder(Module):
        image_features = 128*ceil(height/32)*ceil(width/32)
        hidden_features = 128
        state_features = image_features + hidden_features
        def __init__(self):
            super().__init__()
            self.vision = Sequential(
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
            )
            self.recurrent = GRU(128*4*6, self.hidden_features, batch_first=True)
        def forward(self, image, hidden=None, done=None):
            assert image.ndim == 5
            image = image.div(255)
            image = image.permute(0, 1, 4, 2, 3) # [バッチ、ステップ、高さ、横幅、チャンネル] から [バッチ、ステップ、チャンネル、高さ、横幅] まで
            batches, steps, channels, height, width = image.shape
            vision_image = self.vision(image.reshape(batches*steps, channels, height, width))
            vision_feature = vision_image.reshape(batches, steps, -1)
            pooled_vision_feature = adaptive_avg_pool2d(vision_image, (4, 6)).reshape(batches, steps, -1)
            if done is None:
                recurrent_feature, hidden = self.recurrent(pooled_vision_feature, hidden)
            else:
                assert done.shape == (batches, steps)
                recurrent_feature = pooled_vision_feature.new_zeros(batches, steps, self.hidden_features)
                for t in range(steps):
                    recurrent_feature[:, t:t+1, :], hidden = self.recurrent(pooled_vision_feature[:, t:t+1, :], hidden)
                    hidden = hidden*done[None, :, t:t+1].logical_not()
            feature = cat((vision_feature, recurrent_feature), 2)
            # feature.shape == [バッチ、ステップ、特徴]
            return feature, hidden
    encoder = Encoder()
    actor = Sequential(
        Linear(encoder.state_features, 128),
        ReLU(),
        Linear(128, 7)
    )
    critic = Sequential(
        Linear(encoder.state_features, 128),
        ReLU(),
        Linear(128, 1)
    )
    return ModuleDict(dict(
        encoder=encoder,
        actor=actor,
        critic=critic
    ))
