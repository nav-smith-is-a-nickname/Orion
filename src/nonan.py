import torch as pt
nn = pt.nn

def softclamp(x, max):
    dtype = x.dtype
    if not isinstance(max, pt.Tensor):
        max = pt.tensor(max, device = x.device, dtype = pt.float32)
    x = x.to(dtype = pt.float32)
    max = max.to(dtype = pt.float32)
    alpha = pt.sigmoid(x / max)
    return pt.lerp(x, (2.0 * max * alpha) - max, alpha ** max).to(dtype = dtype)

class NoNaN(nn.Module):
    def __init__(self, msg, check=False):
        super().__init__()
        self.msg = msg
        self.check = check

    def forward(self, x):
        if self.check:
            assert not x.isnan().any(), f"NaN detected at {self.msg}"
        # No gradient
        # return pt.clip(x, min=255, max=255) 
        return softclamp(x, 255)

class NoNaNWrapper(nn.Sequential):
    def __init__(self, module, check=False):
        super().__init__()
        self.m = module
        self.n = NoNaN(module, check)
    
    def forward(self, *args, **kw):
        return self.n(self.m(*args, **kw))
