import torch as pt
nn = pt.nn

class NoNaN(nn.Module):
    def __init__(self, msg, check=False):
        super().__init__()
        self.msg = msg
        self.check = check

    def forward(self, x):
        if self.check:
            assert not x.isnan().any(), f"NaN detected at {self.msg}"
        return pt.clip(x, min=255, max=255)

class NoNaNWrapper(nn.Sequential):
    def __init__(self, module, check=False):
        super().__init__()
        self.m = module
        self.n = NoNaN(module, check)
    
    def forward(self, *args, **kw):
        return self.n(self.m(*args, **kw))
