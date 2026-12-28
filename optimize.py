import torch as pt
from model import TextPredictorLLM
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
from tqdm import tqdm
from itertools import batched

m = GPT2LMHeadModel.from_pretrained('openai-community/gpt2-xl').transformer.wte
m.weight.requires_grad_(False)
t = GPT2Tokenizer.from_pretrained('openai-community/gpt2-xl')
print(t.encode("hello world <|start|><|endofsystemturn|><|endofuserturn|>"))

def train_str(str: str, model: TextPredictorLLM, tokenizer, opt: pt.optim.Optimizer, embedding, pbar, step=None):
    embedding.requires_grad_(False)
    tokens = tokenizer.encode(str, return_tensors="pt").to(model.device)
    model.train()
    l = None
    progbar = range(tokens.shape[-1])
    loss = pt.tensor(0.0)
    opt.zero_grad()
    c = 0
    for i in progbar:
        if(i < 1):
            continue
        else:
            inp = embedding(tokens[..., :i])
            nextoken = tokens[..., i]
            out = model(inp, lambda x: pbar.set_postfix_str(f"Token #: {i}, {(l.item() * len(tokens)) / c if l is not None else "unknown"}, {x.__class__.__name__}")).squeeze()
            loss = (-pt.log(out[nextoken]))/(len(tokens) if (step is None) else step)
            loss.backward()
            assert not loss.isnan().any(), "NaN"
            c += 1
            if l is not None:
                l = l + loss
            else:
                l = loss
            yield (tokenizer.decode([out.argmax().item()]), i)
    if step is None:
        opt.step()
        return
    if step is True:
        opt.step()

def optimize(dataset: list[str], model: TextPredictorLLM | None = None, tokenizer=t, embedding: pt.nn.Embedding = m, every = None, device=pt.device("cuda"), dtype=pt.float16, save=None, lr=0.0003, step=None):
    if model is None:
        model = TextPredictorLLM(32, embedding.num_embeddings, embedding.embedding_dim, embedding.embedding_dim * 2, 320, 1600, 256, device=device, dtype=dtype)
    optim = pt.optim.AdamW(model.parameters(), lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    model.train()
    hvj = tqdm(dataset)
    j = 0
    for d in hvj:
        pt.save(m.state_dict(), "model.pt" if save is None else save)
        j += 1
        for i in train_str(d, model, tokenizer, optim, embedding, hvj, step=step):
            hvj.set_postfix_str(f"Token #: {i[1]}, : {i[0]}")
            if (((j % 1000) > 998) or ((i[1] % 500) > 498)) and (save is not None):
                pt.save(model.state_dict(), save)
    return model
    