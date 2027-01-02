import torch as pt
Tensor = pt.Tensor
nn = pt.nn
Linear = nn.Linear
Module = nn.Module
Dropout = nn.Dropout
LayerNorm = nn.LayerNorm
F = nn.functional
MultiheadAttention = nn.MultiheadAttention
import swa
MultiHeadAttentionWithSWA = swa.MultiHeadAttentionWithSWA
import rope
RotaryPositionEmbedding = rope.RotaryPositionEmbedding
import inspect
import random
R = random.random
import math
sqrt = math.sqrt
import time
S = time.sleep

def _nop(x):
    return x

def _len(x, dim):
    x = (x * x).sum(dim).sqrt()
    if dim is not None:
        return x.unsqueeze(dim)
    return x

def _norm(x, dim = -1):
    return (x / _len(x, dim)) * 2.0

def _clamp(x, y = None):
    if y is None:
        y = inspect.currentframe().f_back.f_lineno
    assert not x.isnan().any(), f"NaN detected at {y}"
    return x.clamp(min=-256, max=256)

# Thanks Claude for FiLM
class FiLM(nn.Module):
    def __init__(self, d, **kw):
        super().__init__()
        self.to_params = nn.Linear(d, 2 * d, **kw)

    def forward(self, h_cur, h_prev):
        gamma, beta = self.to_params(h_prev).chunk(2, dim=-1)
        return (1 + gamma) * h_cur + beta

class RangedAttention(Module):
    q: nn.Linear
    k: nn.Linear
    v: nn.Linear
    headsize: int
    alpha: nn.Parameter
    local_size: int

    def __init__(self, inpdim, headcount, local_size, **kw):
        super().__init__()
        self.q = nn.Linear(inpdim, inpdim, **kw)
        self.k = nn.Linear(inpdim, inpdim, **kw)
        self.v = nn.Linear(inpdim, inpdim, **kw)
        self.headsize = inpdim // headcount
        self.local_size = local_size
        alpha = 0.25 if (R() < 0.5) else 0.75
        self.alpha = nn.Parameter(pt.tensor(alpha, device = self.q.weight.device, dtype = self.q.weight.dtype))

    def forward(self, x):
        local_size = self.local_size
        seqlen = x.shape[-2]
        if seqlen >= self.local_size:
            return pt.tensor(0.0, device = x.device, dtype = x.dtype)
        l = 1.0/sqrt(seqlen)
        q = pt.cat(self.q(x[..., -local_size:, :]).unsqueeze(-3).split(self.headsize, dim=-1), dim=-3)
        k = pt.cat(self.k(x[..., :-local_size, :]).unsqueeze(-3).split(self.headsize, dim=-1), dim=-3)
        v = pt.cat(self.v(x[..., :-local_size, :]).unsqueeze(-3).split(self.headsize, dim=-1), dim=-3)
        del x
        x = (q @ k.transpose(-2, -1)) * l
        x = F.softmax(x, dim = -1)
        x = x @ v
        x = pt.cat([i.squeeze(-3) for i in pt.split(x, 1, dim=-3)], dim=-1)
        if (seqlen - local_size) > 0:
            x = F.pad(x, (0, 0, seqlen-local_size, 0), value = 0)
        return x.squeeze()

class TextPredictionLayer(Module):
    r"""TransformerDecoderLayer is made up of self-attn, conv attn, and feedforward network.

    Idontknowwhattocallitformer: Less than O(n log n) attention decoder-only Transformer with FiLM-based residual 'thought vector'.
    Uses LQA (Locally Quadratic Attention), which has O(l * (l + n) + (n - l) * w) (long story short its less than O(n^2).)
    Long story long, `l` is the local context size, and `w` is the sliding window size.
    For a 131k-token context size, 256-token window size, and 2048-token local context size, this resolves to:
    O(305,659,904) 
    As compared to a regular Transformer:
    O(17,179,869,184)
    A 56.2x improvement.
    For a 3072-token context size, 256-token window size, and 2048-token local context size, this resolves to:
    O(10,747,904)
    As compared to a regular Transformer:
    O(9,437,184)
    87% slower.

    This module is an implementation of it, as a singular layer.
    Args:
        d_model: the number of expected features in the input (required).
        nhead: the number of heads in the multiheadattention models (required).
        dim_feedforward: the dimension of the feedforward network model (default=2048).
        dropout: the dropout value (default=0.1).
        activation: the activation function of the intermediate layer. Default: gelu
        layer_norm_eps: the eps value in layer normalization components (default=1e-5).
        batch_first: If ``True``, then the input and output tensors are provided
            as (batch, seq, feature). Default: ``False`` (seq, batch, feature).
        norm_first: if ``True``, layer norm is done prior to self attention, multihead
            attention and feedforward operations, respectively. Otherwise it's done after.
            Default: ``False`` (after).
        bias: If set to ``False``, ``Linear`` and ``LayerNorm`` layers will not learn an additive
            bias. Default: ``True``.
    """

    __constants__ = ["norm_first"]

    def __init__(
        self,
        d_model: int,
        local_size: int,
        window_size: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        layer_norm_eps: float = 1e-5,
        batch_first: bool = False,
        norm_first: bool = False,
        bias: bool = True,
        num = None,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.num = num
        self.self_attn = MultiheadAttention(
            d_model,
            nhead,
            dropout=dropout,
            batch_first=batch_first,
            bias=bias,
            **factory_kwargs,
        )
        activation = nn.GELU("tanh")
        self.conv_attn = MultiHeadAttentionWithSWA(d_model, d_model, 32, False, window_size, device, dtype)
        self.local_size = local_size
        # Implementation of Feedforward model
        self.linear1 = Linear(d_model, dim_feedforward, bias=bias, **factory_kwargs)
        self.dropout = Dropout(dropout)
        self.linear2 = Linear(dim_feedforward, d_model, bias=bias, **factory_kwargs)

        self.norm_first = norm_first
        self.norm1 = LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        self.norm2 = LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)
        self.dropout3 = Dropout(dropout)

        self.posmbed = RotaryPositionEmbedding(d_model // nhead, **factory_kwargs)
        self.t = pt.ones(1, **factory_kwargs)
        self.film = FiLM(dim_feedforward, **factory_kwargs)
        self.residual_tensor = []

        self.activation = activation
        self.globalattn = RangedAttention(d_model, nhead, local_size, **factory_kwargs)
    
    def rope(self, x):
        nobatch = len(x.shape) < 3
        if nobatch:
            x = x.unsqueeze(0)
        ret = pt.cat(pt.split(self.posmbed(pt.cat(pt.split(x.unsqueeze(-3), self.posmbed.d, dim = -1), dim = -3)), 1, dim=-3), dim=-1).squeeze(-3)
        ret = _clamp(ret)
        if nobatch:
            return ret.squeeze(0)
        return ret

    def forward(
        self,
        tgt: Tensor,
        prog
    ) -> Tensor:
        # see Fig. 1 of https://arxiv.org/pdf/2002.04745v1.pdf

        x = tgt
        tgt_is_causal = True
        if self.norm_first:
            prog(self.self_attn)
            x = x + _clamp(self._sa_block(
                self.norm1(x), tgt_is_causal
            ))
            prog(self.linear1)
            x = x + _clamp(self._ff_block(self.norm2(x)))
        else:
            prog(self.self_attn)
            x = _clamp(self.norm1(
                x + self._sa_block(x, tgt_is_causal)
            ))
            prog(self.linear2)
            x = _clamp(self.norm2(x + self._ff_block(x)))

        return _norm(x)

    # self-attention block
    def _sa_block(
        self,
        x: Tensor,
        is_causal: bool = True,
    ) -> Tensor:
        t = self.t
        if x.shape[-2] <= self.local_size:
            return self.self_attn(
                _clamp(pt.lerp(_clamp(self.rope(x)), x, t)),
                _clamp(pt.lerp(_clamp(self.rope(x)), x, t)),
                _clamp(x),
                attn_mask=pt.triu(
                    pt.full((x.shape[-2], x.shape[-2]), float("-inf"), dtype=x.dtype, device=x.device),
                    diagonal=1,
                ) if is_causal else None,
                key_padding_mask=None,
                is_causal=is_causal,
                need_weights=False,
            )[0]
        glbl = self.globalattn(x)
        y = x[..., :-self.local_size, :]
        z = x[..., -self.local_size:, :]
        y = y.squeeze()
        if len(y.shape) < 2:
            y = y.unsqueeze(0)
        is_causal = False
        y = self.self_attn(
            _clamp(pt.lerp(self.rope(y), y, t)),
            _clamp(pt.lerp(self.rope(y), y, t)),
            _clamp(y),
            attn_mask=pt.triu(
                    pt.full((self.local_size, self.local_size), float("-inf"), dtype=y.dtype, device=y.device),
                    diagonal=1,
                ) if is_causal else None,
            key_padding_mask=None,
            is_causal=is_causal,
            need_weights=False,
        )[0]
        del x
        z = _clamp(self.conv_attn(z))

        y = y.squeeze()
        if len(y.shape) < 2:
            y = y.unsqueeze(0)
        
        return self.dropout1((pt.cat((z, y), dim=-2) 
        + glbl
        ) * 0.5)

    # feed forward block
    def _ff_block(self, x: Tensor) -> Tensor:
        x = _clamp(self.linear1(x))
        x = self.activation(x)
        if len(self.residual_tensor) > 0:
            y = _clamp(self.residual_tensor[0])
            x = _clamp(self.film(x, y))
            del y
        self.residual_tensor = [x.detach().mean(dim=-2, keepdim=True)]
        self.residual_tensor[0].requires_grad_(False)
        x = _clamp(self.linear2(self.dropout(x)))
        return self.dropout3(x) + 0.01
