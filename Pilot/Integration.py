

# --- 2026-12-15 ---
import torch, torch.nn as nn, torch.nn.functional as F
import math

class LayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.w = nn.Parameter(torch.ones(dim))
        self.b = nn.Parameter(torch.zeros(dim))
        self.eps = eps
    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        return self.w * (x - mean) / torch.sqrt(var + self.eps) + self.b

class Attention(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.heads, self.dh = heads, dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.heads, self.dh).transpose(1, 2)
        k = k.view(B, T, self.heads, self.dh).transpose(1, 2)
        v = v.view(B, T, self.heads, self.dh).transpose(1, 2)
        scale = math.sqrt(self.dh)
        attn = (q @ k.transpose(-2, -1)) / scale
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out(out)

class Block(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.ln1 = LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.ln2 = LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

class LLM(nn.Module):
    def __init__(self, vocab_size, dim=256, depth=4, heads=4, max_len=128):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.ln_f = LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        self.max_len = max_len
    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss

    def generate(self, idx, max_new_tokens=50, temperature=0.8):
        for _ in range(max_new_tokens):
            logits, _ = self.forward(idx)
            logits = logits[:, -1, :] / temperature
            next_tok = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat([idx, next_tok], dim=1)
        return idx

# --- Training ---
torch.manual_seed(42)
text = "the quick brown fox jumps over the lazy dog. " * 200
vocab = sorted(set(text))
stoi, itos = {c: i for i, c in enumerate(vocab)}, {i: c for i, c in enumerate(vocab)}
data = torch.tensor([stoi[c] for c in text])
X, y = data[:-1], data[1:]

model = LLM(len(vocab), dim=128, depth=3, heads=4, max_len=64)
opt = torch.optim.Adam(model.parameters(), lr=3e-4)
for epoch in range(50):
    for i in range(0, len(X) - 64, 32):
        xb, yb = X[i:i+64], y[i:i+64]
        _, loss = model(xb, yb)
        opt.zero_grad(); loss.backward(); opt.step()
    if epoch % 10 == 0: print(f"Epoch {epoch}: loss={loss.item():.4f}")

# --- Generation ---
ctx = torch.tensor([[stoi[c] for c in "the quick"]], dtype=torch.long)
print(model.generate(ctx, max_new_tokens=100).tolist())   
