import torch as pt
import torch.nn as nn
F = nn.functional
from nonan import NoNaNWrapper, NoNaN
from layer import TextPredictionLayer
import inspect
r"""from attention import LocallyQuadraticAttention

class TextPredictionLayer(nn.Module):
    attention: LocallyQuadraticAttention
    feedforward1: nn.Linear
    feedforward2: nn.Linear
    activation: nn.Module
    ffblock: nn.Sequential
    residual_tensor: pt.Tensor
    nonan: bool

    def __init__(self, dim: int, feedforward_dim: int, head_count: int, local_size: int, window_size: int = 512, batch_count: int | None = None, activation: nn.Module = nn.GELU("tanh"), device: pt.device = pt.device("cpu"), dtype: pt.dtype = pt.float32):
        super().__init__()
        self.attention = NoNaNWrapper(LocallyQuadraticAttention(dim, head_count, local_size, window_size, device, dtype))
        self.feedforward1 = NoNaNWrapper(nn.Linear(dim, feedforward_dim, True, device, dtype))
        self.feedforward2 = NoNaNWrapper(nn.Linear(feedforward_dim, dim, True, device, dtype))
        self.activation = NoNaNWrapper(activation)
        if batch_count is not None:
            t = (batch_count, feedforward_dim)
        else:
            t = [feedforward_dim]
        self.register_buffer("residual_tensor", pt.zeros(t, device=device, dtype=dtype, requires_grad=False), persistent=False)
        self.m = NoNaNWrapper(nn.Linear(feedforward_dim, feedforward_dim, device=device, dtype=dtype))
        self.nonan = False

    def forward(self, x: pt.Tensor) -> pt.Tensor:
        x = x + self.attention(x)
        if self.nonan:
            assert not pt.isnan(x).any(), "NaN detected!"
        y = self.feedforward1(x)
        if self.nonan:
            assert not pt.isnan(y).any(), "NaN detected!"
        z = y + self.m(self.residual_tensor)
        if self.nonan:
            assert not pt.isnan(x).any(), "NaN detected!"
        self.residual_tensor = pt.sum(y, dim=-2).squeeze().detach()
        self.residual_tensor.requires_grad_(False)
        del y
        y = self.activation(z)
        del z
        y = self.feedforward2(y)
        if self.nonan:
            assert not pt.isnan(y).any(), "NaN detected!"
        return y + x

class Squeeze(nn.Module):
    def forward(self, x: pt.Tensor) -> pt.Tensor:
        return pt.squeeze(x)

class Avg(nn.Module):
    dim: int

    def __init__(self, dim: int = -2, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dim = dim

    def forward(self, x: pt.Tensor) -> pt.Tensor:
        return pt.mean(x, self.dim)

class _TextPredictorLLM(nn.Sequential):
    def __init__(self, layer_count: int, token_count: int, device: pt.device = pt.device("cpu"), dtype: pt.dtype = pt.float32, *args, **kwargs):
        a = [NoNaNWrapper(ToWrap(TextPredictionLayer(*args, device=device, dtype=dtype, **kwargs), device, dtype)) for _ in range(layer_count)]
        size = TextPredictionLayer(*args, device=device, dtype=dtype, **kwargs).feedforward2[0].out_features
        final1 = NoNaNWrapper(ToWrap(nn.Linear(size, token_count, device=device, dtype=dtype), device, dtype))
        final2 = NoNaNWrapper(ToWrap(nn.Linear(token_count, token_count, device=device, dtype=dtype), device, dtype))
        super().__init__(*a, final1, nn.GELU("tanh"), Avg(-2), final2, nn.Softmax(-1))"""

class _PossiblyUnsqueeze(nn.Module):
    def forward(self, x: pt.Tensor) -> pt.Tensor:
        if len(x.shape) < 2:
            return x.unsqueeze(-2)
        return x

class ToWrap(nn.Module):
    def __init__(self, m, d, dt):
        super().__init__()
        self.m = m
        self.d = d
        self.dt = dt
    
    def forward(self, *args, **kw):
        return self.m(*args, **kw).to(device=self.d, dtype = self.dt)

class Reduce(nn.Module):
    scales: nn.ModuleList
    activation: nn.Module = nn.GELU("tanh")
    final: nn.Linear

    def __init__(self, dim, outputdim, scalecount = 4, device = pt.device("cpu"), dtype = pt.bfloat16):
        kw = { "device": device, "dtype": dtype }
        super().__init__()
        self.scales = nn.ModuleList([nn.ModuleList([nn.Linear(dim, dim, **kw), nn.Linear(dim, dim, **kw)]) for _ in range(scalecount)])
        self.final = nn.Linear(dim * scalecount, outputdim, **kw)

    def getscale(self, nn, nn2, x):
        x = F.softmax(self.activation(nn(x)), dim = -2).mean(-1, keepdim = True) * nn2(x)
        return x.sum(dim = -2, keepdim = True)
    
    def forward(self, x):
        y = pt.cat([self.getscale(i[0], i[1], x) for i in self.scales], dim = -1)
        return self.final(y)

def __flat(x):
    for i in x:
        if isinstance(i, list):
            yield from __flat(i)
        else: 
            yield i

def _flat(x):
    return list(__flat(x))

class Mean(nn.Module):
    def forward(self, x):
        x = x.mean(dim = -2)
        return x

class FinalLinear(nn.Linear):
    pass

class TextPredictorLLM(nn.Module):
    def __init__(self, 
                       layer_count: int, 
                       token_count: int, 
                       dim: int, 
                       feedforward_dim: int, 
                       head_count: int, 
                       local_size: int, 
                       window_size: int = 512, 
                       device: pt.device = pt.device("cpu"), 
                       dtype: pt.dtype = pt.bfloat16):
        super().__init__()
        self.l = nn.ModuleList([
                         _PossiblyUnsqueeze(),
                         *_flat([[TextPredictionLayer(d_model = dim, local_size = local_size, window_size = window_size, nhead = head_count, dim_feedforward = feedforward_dim, bias = True, num = i, device = device, dtype = dtype), NoNaN("TextPredictorLayer")] for i in range(layer_count)]),
                         FinalLinear(dim, token_count, device = device, dtype = dtype),
                         Mean(),
                         NoNaN(""),
                         nn.Softmax(dim = -1)
                         ])
        
        self.device = device
        self.dtype = dtype
    
    def forward(self, x, prog = None):
        if len(x.shape) < 3:
            x = x.unsqueeze(0)
        for i in self.l:
            p_ = len(inspect.signature(i.forward).parameters) > 1
            if (prog is not None) and not p_:
                prog(i)
                x = i(x)
            elif p_:
                x = i(x, prog)
            else:
                x = i(x)
        if prog is not None:
            prog(f"Done.")
        return x
        
