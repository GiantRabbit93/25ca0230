from torch.nn import Identity, Linear, ModuleDict
from .Encoder import Encoder
def build(width, height):
    encoder_features = 3*height*width
    encoder = Encoder(vision=Identity())
    actor = Linear(encoder_features, 7)
    critic = Linear(encoder_features, 1)
    return ModuleDict(dict(
        encoder=encoder,
        actor=actor,
        critic=critic
    ))
