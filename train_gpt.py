# retrains the Mini-GPT with a held-out set (the first one was never saved)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# same model as in train_vqvae.py
class MiniGPT(nn.Module):
    def __init__(self, vocab_size=513, seq_len=64, embed_dim=256, num_heads=8, num_layers=6):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(seq_len, embed_dim)
        layer = nn.TransformerEncoderLayer(embed_dim, num_heads, embed_dim * 4, dropout=0.1, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers)
        self.to_logits = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        n = x.shape[1]
        h = self.token_emb(x) + self.pos_emb(torch.arange(n, device=x.device))
        mask = nn.Transformer.generate_square_subsequent_mask(n, device=x.device)
        return self.to_logits(self.transformer(h, mask=mask, is_causal=True))


def add_sos(y):
    # input is the sequence shifted right by one, starting with SOS (512)
    sos = torch.full((len(y), 1), 512, device=y.device)
    return torch.cat([sos, y[:, :-1]], dim=1)


def cross_entropy(model, data, dev):
    model.eval()
    total = 0
    with torch.no_grad():
        for i in range(0, len(data), 256):
            y = data[i:i+256].to(dev)
            out = model(add_sos(y))
            total += F.cross_entropy(out.reshape(-1, 513), y.reshape(-1), reduction='sum').item()
    return total / data.numel()


if __name__ == '__main__':
    dev = 'cuda' if torch.cuda.is_available() else 'mps'
    data = torch.from_numpy(np.load('data/celeba_8x8_latents.npy').astype(np.int64)).reshape(-1, 64)

    # keep 10% of the faces away from training
    idx = np.random.RandomState(42).permutation(len(data))
    n_val = len(data) // 10
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    np.savez_compressed('data/split.npz', train=train_idx.astype(np.int32), val=val_idx.astype(np.int32))
    train, val = data[train_idx], data[val_idx]
    print('train', len(train), 'held-out', len(val), dev, flush=True)

    torch.manual_seed(42)
    model = MiniGPT().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)

    for epoch in range(10):
        model.train()
        total, steps = 0, 0
        for b in torch.randperm(len(train)).split(256):
            y = train[b].to(dev)
            loss = F.cross_entropy(model(add_sos(y)).reshape(-1, 513), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
            steps += 1
            if steps % 100 == 0:
                print(epoch + 1, steps, round(total / steps, 4), flush=True)
        torch.save(model.state_dict(), 'models/mini_gpt.pth')
        print(f'epoch {epoch+1} train loss {total/steps:.4f} held-out {cross_entropy(model, val, dev):.4f}', flush=True)

    # dropout is off here, so these two can be compared fairly
    print('final train CE', round(cross_entropy(model, train, dev), 4))
    print('final held-out CE', round(cross_entropy(model, val, dev), 4))
