"""A small pre-LN GPT."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.out = nn.Linear(4 * d, d, bias=False)

    def attn(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, T, d))

    def residual(self, x):
        """f(x, theta): the update this block adds to the residual stream."""
        a = self.attn(self.ln1(x))
        return a + self.out(F.gelu(self.fc(self.ln2(x + a))))

    def forward(self, x):
        return x + self.residual(x)


class GPT(nn.Module):
    def __init__(self, V=1024, d=128, L=2, h=4, T=64):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.pos = nn.Parameter(torch.zeros(T, d))
        self.blocks = nn.ModuleList([Block(d, h) for _ in range(L)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        for n, p in self.named_parameters():
            if p.dim() == 2 and n != 'pos':
                nn.init.normal_(p, std=0.02)
            if n.endswith('proj.weight') or n.endswith('out.weight'):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * L))

    def forward(self, idx):
        x = self.emb(idx) + self.pos[: idx.shape[1]]
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))
