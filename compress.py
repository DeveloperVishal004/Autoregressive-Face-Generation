# compress the Mini-GPT with INT8 and pruning, and compare on CPU
import copy
import os
import time
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
import matplotlib.pyplot as plt
from train_gpt import MiniGPT, add_sos, cross_entropy

warnings.filterwarnings('ignore')
torch.set_num_threads(1)   # set once here, INT8 ignores it if changed later
if 'fbgemm' not in torch.backends.quantized.supported_engines:
    torch.backends.quantized.engine = 'qnnpack'   # needed on ARM / Apple chips
# the transformer fast path crashes on INT8 layers, so it is off for every model
torch.backends.mha.set_fastpath_enabled(False)

data = torch.from_numpy(np.load('data/celeba_8x8_latents.npy').astype(np.int64)).reshape(-1, 64)
split = np.load('data/split.npz')
train = data[split['train']]
val = data[split['val'][:5000]]    # already shuffled, 5000 faces = 320k tokens
x = add_sos(val[:16])              # fixed batch for timing
rows = []


def latency(models, rounds=10):
    # take turns between models, so a slow moment on the laptop hits all of them
    total = [0] * len(models)
    with torch.no_grad():
        for r in range(rounds + 1):
            for i, model in enumerate(models):
                t = time.time()
                for _ in range(10):
                    model(x)
                if r > 0:          # first round is warm up
                    total[i] += time.time() - t
    return [t / (rounds * 10) * 1000 for t in total]


def measure(name, model):
    model.eval()
    # INT8 layers hide their weights from parameters(), so count from the state dict
    n, nonzero = 0, 0
    for v in model.state_dict().values():
        for w in (v if isinstance(v, tuple) else [v]):
            if torch.is_tensor(w) and w.dim() > 0:
                w = w.int_repr() if w.is_quantized else w
                n += w.numel()
                nonzero += (w != 0).sum().item()
    torch.save(model.state_dict(), 'tmp.pth')
    mb = os.path.getsize('tmp.pth') / 1e6
    os.remove('tmp.pth')
    ce = cross_entropy(model, val, 'cpu')
    rows.append((name, model, mb, ce))
    print(f'{name:16s} params {n/1e6:.2f}M nonzero {nonzero/1e6:.2f}M  {mb:.2f} MB  CE {ce:.4f}', flush=True)


def prune_model(model, amount):
    model = copy.deepcopy(model)
    layers = [(m, 'weight') for m in model.modules() if isinstance(m, nn.Linear)]
    prune.global_unstructured(layers, pruning_method=prune.L1Unstructured, amount=amount)
    for m, name in layers:
        prune.remove(m, name)      # makes the zeros permanent
    return model


def finetune(model, steps):
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = copy.deepcopy(model).to(dev).train()
    layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    masks = [(m.weight != 0).float() for m in layers]
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    for b in torch.randperm(len(train))[:steps * 256].split(256):
        y = train[b].to(dev)
        loss = F.cross_entropy(model(add_sos(y)).reshape(-1, 513), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for m, mask in zip(layers, masks):
                m.weight *= mask   # keep pruned weights at zero
    return model.cpu()


torch.manual_seed(42)
gpt = MiniGPT()
gpt.load_state_dict(torch.load('models/mini_gpt.pth', map_location='cpu'))
measure('baseline', gpt)
measure('baseline + ft', finetune(gpt, 100))   # fair comparison for the pruned + ft models
measure('INT8', torch.ao.quantization.quantize_dynamic(gpt, {nn.Linear}, dtype=torch.qint8))
for amount in [0.3, 0.5]:
    p = prune_model(gpt, amount)
    measure(f'prune {amount:.0%}', p)
    measure(f'prune {amount:.0%} + ft', finetune(p, 100))   # 100 steps, about 1/7 of an epoch

for row, ms in zip(rows, latency([row[1] for row in rows])):
    print(f'{row[0]:16s} {ms:.1f} ms')

for name, model, mb, ce in rows:
    plt.scatter(mb, ce)
    side = -90 if 'ft' in name else 8    # fine-tuned labels on the left
    plt.annotate(name, (mb, ce), xytext=(side, -3), textcoords='offset points')
plt.xlabel('model size (MB)')
plt.ylabel('held-out cross-entropy')
plt.title('Mini-GPT: cross-entropy vs size')
plt.xlim(8, 24)
plt.savefig('images/compression_plot.png', dpi=150)
