from .dwcnn1024_gru8_linear128 import build as dwcnn1024_gru8_linear128
from .dwcnn1024_gru8 import build as dwcnn1024_gru8
from .dwcnn1024_p4x6gru32_linear128 import build as dwcnn1024_p4x6gru32_linear128
from .dwcnn1024_p4x6gru16_linear128 import build as dwcnn1024_p4x6gru16_linear128
from .dwcnn1024_p4x6gru8_linear128 import build as dwcnn1024_p4x6gru8_linear128
from .dwcnn1024 import build as dwcnn1024
from .dwcnn512_gru16 import build as dwcnn512_gru16
from .dwcnn512_p4x6gru16_linear128 import build as dwcnn512_p4x6gru16_linear128
from .dwcnn512 import build as dwcnn512
from .dwcnn256_gru64 import build as dwcnn256_gru64
from .dwcnn256_gru32 import build as dwcnn256_gru32
from .dwcnn256_p4x6gru32_linear128 import build as dwcnn256_p4x6gru32_linear128
from .dwcnn256 import build as dwcnn256
from .dwcnn128_gru128 import build as dwcnn128_gru128
from .dwcnn128_p4x6gru128_linear128 import build as dwcnn128_p4x6gru128_linear128
from .dwcnn128p4x6_gru128 import build as dwcnn128p4x6_gru128
from .dwcnn128p4x6_gru128_linear128 import build as dwcnn128p4x6_gru128_linear128
from .dwcnn128p4x6linear128_gru128 import build as dwcnn128p4x6linear128_gru128
from .dwcnn128_gru64 import build as dwcnn128_gru64
from .dwcnn128p4x6_gru64 import build as dwcnn128p4x6_gru64
from .dwcnn128 import build as dwcnn128
from .dwcnn64_gru256 import build as dwcnn64_gru256
from .dwcnn64_gru128 import build as dwcnn64_gru128
from .dwcnn64p4x6_gru128 import build as dwcnn64p4x6_gru128
from .dwcnn64_gru64 import build as dwcnn64_gru64
from .dwcnn64p4x6_gru64 import build as dwcnn64p4x6_gru64
from .dwcnn64_gru32 import build as dwcnn64_gru32
from .dwcnn64_gru16 import build as dwcnn64_gru16
from .dwcnn64_gru8 import build as dwcnn64_gru8
from .dwcnn64 import build as dwcnn64
from .cnn1024_gru8_linear128 import build as cnn1024_gru8_linear128
from .cnn1024_gru8 import build as cnn1024_gru8
from .cnn1024 import build as cnn1024
from .cnn128 import build as cnn128
from .cnn128_gru128 import build as cnn128_gru128
from .raw import build as raw

builder_dict = dict(
    dwcnn1024_gru8_linear128=dwcnn1024_gru8_linear128,
    dwcnn1024_gru8=dwcnn1024_gru8,
    dwcnn1024_p4x6gru32_linear128=dwcnn1024_p4x6gru32_linear128,
    dwcnn1024_p4x6gru16_linear128=dwcnn1024_p4x6gru16_linear128,
    dwcnn1024_p4x6gru8_linear128=dwcnn1024_p4x6gru8_linear128,
    dwcnn1024=dwcnn1024,
    dwcnn512_gru16=dwcnn512_gru16,
    dwcnn512_p4x6gru16_linear128=dwcnn512_p4x6gru16_linear128,
    dwcnn512=dwcnn512,
    dwcnn256_gru64=dwcnn256_gru64,
    dwcnn256_gru32=dwcnn256_gru32,
    dwcnn256_p4x6gru32_linear128=dwcnn256_p4x6gru32_linear128,
    dwcnn256=dwcnn256,
    dwcnn128_gru128=dwcnn128_gru128,
    dwcnn128_gru64=dwcnn128_gru64,
    dwcnn128_p4x6gru128_linear128=dwcnn128_p4x6gru128_linear128,
    dwcnn128p4x6_gru128=dwcnn128p4x6_gru128,
    dwcnn128p4x6_gru128_linear128=dwcnn128p4x6_gru128_linear128,
    dwcnn128p4x6linear128_gru128=dwcnn128p4x6linear128_gru128,
    dwcnn128p4x6_gru64=dwcnn128p4x6_gru64,
    dwcnn128=dwcnn128,
    dwcnn64_gru256=dwcnn64_gru256,
    dwcnn64_gru128=dwcnn64_gru128,
    dwcnn64_gru64=dwcnn64_gru64,
    dwcnn64_gru32=dwcnn64_gru32,
    dwcnn64_gru16=dwcnn64_gru16,
    dwcnn64_gru8=dwcnn64_gru8,
    dwcnn64p4x6_gru128=dwcnn64p4x6_gru128,
    dwcnn64p4x6_gru64=dwcnn64p4x6_gru64,
    dwcnn64=dwcnn64,
    cnn1024_gru8_linear128=cnn1024_gru8_linear128,
    cnn1024_gru8=cnn1024_gru8,
    cnn1024=cnn1024,
    cnn128_gru128=cnn128_gru128,
    cnn128=cnn128,
    raw=raw
)
