import torch as pt
from model import TextPredictorLLM
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
import subprocess
import os
import dill
import asyncio
import threading
import matplotlib.pyplot as graph
# @article{dettmers2022optimizers,
#   title={8-bit Optimizers via Block-wise Quantization},
#   author={Dettmers, Tim and Lewis, Mike and Shleifer, Sam and Zettlemoyer, Luke},
#   journal={9th International Conference on Learning Representations, ICLR},
#   year={2022}
# }
from bitsandbytes.optim import AdamW8bit

m = GPT2LMHeadModel.from_pretrained('openai-community/gpt2-xl').transformer.wte
m.weight.requires_grad_(False)
t = GPT2Tokenizer.from_pretrained('openai-community/gpt2-xl')
print(t.encode("hello world <|start|><|endofsystemturn|><|endofuserturn|>"))

class InferenceDaemon:
    def __init__(self, model = None, wte = None, tokenizer = None, stepevery = 524288):
        super().__init__()
        if isinstance(model, str):
            obj_ = InferenceDaemon.load(model)
            self.m = obj_.m
            self.device = obj_.device
            self.dtype = obj_.dtype
            self.wte = obj_.wte
            self.tokenizer = obj_.tokenizer
            self.i = obj_.i
            self.batches = obj_.batches
            self.stepevery = obj_.stepevery
            self.bgsave = obj_.bgsave
            self.bgsave_enabled = obj_.bgsave_enabled
            self.bgsave_path = obj_.bgsave_path
            self.losses = obj_.losses
            self.time = obj_.time
            self.plot = obj_.plot
            self.fig = obj_.fig
            self.ax = obj_.ax
            self.optim = obj_.optim
            del obj_
        else:
            self.m = TextPredictorLLM(32, wte.num_embeddings if wte is not None else 50257, wte.embedding_dim if wte is not None else 1600, 2400, 320, 1600, 128, 512, 512, device = pt.device("cuda"), dtype = pt.bfloat16) if model is None else model
            self.device = next(m.parameters()).device
            self.dtype = next(m.parameters()).dtype
            self.wte = m.to(device = self.device, dtype = self.dtype) if wte is None else wte
            self.tokenizer = tokenizer if tokenizer is not None else t
            self.i = 1
            self.batches = 0
            self.stepevery = stepevery
            self.bgsave = False
            self.bgsave_enabled = False
            self.bgsave_path = ""
            self.losses = []
            self.time = []
            self.plot = None
            self.fig = None
            self.ax = None
            self.optim = None
            self.configure_optimizers()

    def get_ipython_display(self):
        from IPython.display import display, clear_output
        def _display_(x):
            display(x)
            clear_output(wait = True)
        return _display_

    def enable_plot(self, display = None):
        graph.ion()
        self.fig, self.ax = graph.subplots()
        self.plot, = graph.plot(self.time, self.losses)
        self.display = display
    
    def plot_loop(self):
        if self.plot is not None:
            self.plot.set_data(self.time, self.losses)
            self.ax.relim()
            self.ax.autoscale_view()
            self.fig.canvas.draw()
            self.fig.flush_events()
            self.display.display(self.fig)
    
    def close_plot(self):
        if self.fig is not None:
            graph.close(self.fig)
    
    def tombed(self, x):
        param = next(self.model.parameters())
        return self.wte(x.to(device = param.device, dtype = param.dtype))
    
    def forward(self, x):
        return self.m(self.tombed(x))

    def loss(expect, out):
        assert expect.dim() == out.dim()
        if expect.dim() < 2:
            return -pt.log(out[expect.item()])
        else:
            return -pt.log(out.gather(1, expect.long().unsqueeze(1))).mean()
    
    def logloss(self, x):
        print(f"\rLoss: {x}                ", end = "")

    def training_step(self, inp):
        for idx in range(inp.shape[-1]):
            if idx > 0:
                try:
                    thisinp = inp[..., :idx]
                    expect = inp[..., idx]
                    out = self.forward(thisinp)
                    self.i += 1
                    loss = self.loss(expect, out)
                    self.losses.append(loss.item() if not bool(loss.dim() - 1) else loss.mean().item())
                    self.time.append(i)
                    loss = loss / self.stepevery
                    self.logloss(sum(self.losses[-512:]) / min(512, len(self.losses)))
                    loss.backward()
                    if (self.i % self.stepevery) == 0:
                        self.optim.step()
                        self.optim.zero_grad()
                    if self.bgsave:
                        self.bgsave = False
                        self.save(self.bgsave_path)
                except IndexError:
                    pass
    
    def train(self, inp):
        inp = self.tokenizer.encode(inp, return_tensors = "pt").to(device = self.device)
        idx = 0
        while idx < len(inp):
            if idx < self.batches:
                idx += 1
                continue
            self.batches = idx
    
    def disable_bgsave(self):
        self.bgsave_enabled = False
    
    async def bgsave_loop(self, period = 600):
        self.bgsave_enabled = True
        while self.bgsave_enabled:
            await asyncio.sleep(period)
            self.bgsave = True
    
    def bgsave_run(self, period = 600):
        asyncio.run(self.bgsave_loop(period))
    
    def asyncsave(self, name = "model.zip", period = 600):
        self.bgsave_path = name
        threading.Thread(target = self.bgsave_run, args = (period, ), daemon = True).start()
    
    def save(self, filepath):
        cwd = os.getcwd()
        file = "model"
        temp = subprocess.run(
            ["mktemp", "-d"],
            capture_output = True,
            text = True,
            check = True
        ).stdout.strip()
        os.chdir(temp)
        os.mkdir(f"{temp}/{file}")
        pt.save(self.m.state_dict(), f"{temp}/{file}/model")
        dill.dump(self.wte, f"{temp}/{file}/wte")
        with open(f"{temp}/{file}/shape", "xb") as f:
            M = self.m
            state = [M.layer_count, M.token_count, M.dim, M.feedforward_dim, M.head_count, M.local_size, M.window_size, M.w, M.h]
            f.write(dill.dumps(state))
        with open(f"{temp}/{file}/stepevery", "xb") as f:
            f.write(dill.dumps(self.stepevery))
        with open(f"{temp}/{file}/tokenizer", "xb") as f:
            f.write(dill.dumps(self.tokenizer))
        with open(f"{temp}/{file}/progress", "xb") as f:
            f.write(dill.dumps([self.i, self.batches]))
        try: subprocess.run(
            ["zip", "-9", "-r", "-m", filepath if filepath.startswith("/") else os.path.join(cwd, filepath), f"{temp}/{file}"],
            check = True
        )
        except Exception as e:
            subprocess.run(
                ["rm", "-rf", f"{temp}"],
                check = True
            )
            raise e
        else:
            subprocess(
                ["rm", "-rf", f"{temp}"],
                check = True
            )
        finally:
            os.chdir(cwd)

    @staticmethod
    def attempt_load(filepath, device, dtype, *failargs, **failkw):
        if os.path.isfile(filepath):
            return InferenceDaemon.load(filepath, device, dtype)
        return InferenceDaemon(*failargs, **failkw)

    @staticmethod
    def load(filepath, device, dtype):
        name = "model"
        cwd = os.getcwd()
        temp = subprocess.run(
            ["mktemp", "-d"],
            capture_output = True,
            text = True,
            check = True
        ).stdout.strip()
        try:
            os.chdir(temp)
            subprocess.run(
                ["cp", filepath if filepath.startswith("/") else os.path.join(cwd, filepath), f"{temp}/m.zip"],
                check = True
            )
            subprocess.run(
                ["unzip", f"{temp}/m.zip"],
                check = True
            )
            with open(f"{temp}/{name}/shape", "rb") as f:
                shape = dill.load(f)
            model = TextPredictorLLM(*shape, device = device, dtype = dtype)
            model.load_state_dict(pt.load(f"{temp}/{name}/model", weights_only = True))
            with open(f"{temp}/{name}/wte", "rb") as f:
                wte = dill.load(f)
            with open(f"{temp}/{name}/tokenizer", "rb") as f:
                tokenizer = dill.load(f)
            with open(f"{temp}/{name}/stepevery", "rb") as f:
                stepevery = dill.load(f)
            with open(f"{temp}/{name}/progress", "rb") as f:
                i, batches = dill.load(f)
            ret = InferenceDaemon(model, wte, tokenizer, stepevery)
            ret.i = i
            ret.batches = batches
            subprocess.run(
                ["rm", "-rf", f"{temp}/"],
                check = True
            )
            os.chdir(cwd)
            return ret
        except Exception as e:
            subprocess.run(
                ["rm", "-rf", f"{temp}/"],
                check = True
            )
            os.chdir(cwd)
            raise e

    def configure_optimizers(self):
        self.optim = AdamW8bit(self.m.parameters(), lr=2e-5, betas=(0.9, 0.95), weight_decay=0.1)
    
    def serve(self):
        # Maybe one day
        ...
