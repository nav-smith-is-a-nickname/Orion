import torch as pt
import torch.nn as nn
from lucidrains_rope import RotaryEmbedding

class RotaryPositionEmbedding(nn.Module):
    def __init__(self, d: int, base: int = 10_000, **kwargs):
        super().__init__()
        assert d % 2 == 0, "d must be even"
        self.internal = RotaryEmbedding(dim = d, theta = base)
        self.d = d

    def forward(self, x: pt.Tensor):
        seq_len = x.shape[-2]
        return self.internal.rotate_queries_or_keys(x)