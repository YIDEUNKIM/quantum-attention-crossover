"""Transformers whose softmax contrast is the variable of the experiment (D-25).

A fixed temperature constrains nothing, because the weights can grow to cancel it. These families divide by the size of
Q and K, so that |logit| <= t whatever the weights do, and t is a real budget:
    row            t q_j k_m / (|q_j| max |k_m|), a scaled cosine and the natural scale of route C
    frobenius      t q_j k_m / (||Q||_F ||K||_F), where t = 1 is the paper's alpha_0 in its direct form
    paper_product  q_j k_m / (||S||_F^2 ||W_q||_F ||W_k||_F), the paper's alpha_0 as written (Q and K have no bias)
    standard       q_j k_m / sqrt(d), the unconstrained reference
    uniform        no attention at all, the mean of V
With a causal mask each row is scaled by the prefix it can see, so that later tokens cannot leak through the norms. The
last row, which is scenario S2, then has the same scale as the whole matrix.
"""
import math

import torch
import torch.nn as nn

EPS = 1e-8


def rotary_tables(head_dim, max_len, base=10000.0):
    frequencies = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    angles = torch.outer(torch.arange(max_len, dtype=torch.float32), frequencies)
    return angles.cos(), angles.sin()


def rotate(x, cos, sin):
    """Rotary position embedding on the last dimension. Rotations keep the norms that the families divide by."""
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, d_model, heads, family, t, causal, rotary_len=None):
        super().__init__()
        self.heads, self.d, self.family, self.t, self.causal = heads, d_model // heads, family, t, causal
        bias = family != "paper_product"
        self.q, self.k = nn.Linear(d_model, d_model, bias=bias), nn.Linear(d_model, d_model, bias=bias)
        self.v, self.out = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.rotary = rotary_len is not None
        if self.rotary:
            cos, sin = rotary_tables(self.d, rotary_len)
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)
        self.capture = None  # set to a list to record S, Q, K, V and the weight norms

    def accumulate(self, squares):
        return squares.cumsum(-1) if self.causal else squares.sum(-1, keepdim=True)

    def weight_norms(self, layer):
        return layer.weight.view(self.heads, self.d, -1).norm(dim=(1, 2))

    def divisor(self, x, q, k):
        """Broadcasts over batch, head, row and column."""
        if self.family == "standard":
            return math.sqrt(self.d)
        if self.family == "row":
            keys = k.norm(dim=-1)
            top = keys.cummax(-1).values if self.causal else keys.amax(-1, keepdim=True)
            size = q.norm(dim=-1) * top
        elif self.family == "frobenius":
            size = (self.accumulate(q.square().sum(-1)) * self.accumulate(k.square().sum(-1))).sqrt()
        else:
            size = self.accumulate(x.square().sum(-1)).unsqueeze(1) * (self.weight_norms(self.q) * self.weight_norms(self.k))[None, :, None]
        return size.unsqueeze(-1).clamp_min(EPS) / self.t

    def scores(self, x, q, k):
        if self.family == "uniform":
            return torch.zeros(q.shape[:2] + (q.shape[2], k.shape[2]), device=q.device, dtype=q.dtype)
        return q @ k.transpose(-2, -1) / self.divisor(x, q, k)

    def forward(self, x, padding=None):
        batch, length, _ = x.shape
        if padding is not None:
            x = x.masked_fill(padding[..., None], 0.0)
        split = lambda layer: layer(x).view(batch, length, self.heads, self.d).transpose(1, 2)
        q, k, v = split(self.q), split(self.k), split(self.v)
        if self.rotary:
            q, k = rotate(q, self.cos[:length], self.sin[:length]), rotate(k, self.cos[:length], self.sin[:length])
        if padding is not None:
            kept = (~padding)[:, None, :, None]
            q, k = q * kept, k * kept
        scores = self.scores(x, q, k)
        if self.causal:
            scores = scores.masked_fill(~torch.ones(length, length, dtype=torch.bool, device=x.device).tril(), -torch.inf)
        if padding is not None:
            scores = scores.masked_fill(padding[:, None, None, :], -torch.inf)
        if self.capture is not None:
            self.capture.append({"S": x, "Q": q, "K": k, "V": v, "w_q": self.weight_norms(self.q), "w_k": self.weight_norms(self.k), "w_v": self.weight_norms(self.v)})
        output = (scores.softmax(-1) @ v).transpose(1, 2).reshape(batch, length, -1)
        return self.out(output)


class PromoterClassifier(nn.Module):
    """The authors' single-layer model: pretrained token embedding, rotary positions, no layer norm, the first token classifies."""

    def __init__(self, embedding, heads, d_ff, max_len, family, t, classes=2, dropout=0.1):
        super().__init__()
        d_model = embedding.shape[1]
        self.embedding = nn.Embedding.from_pretrained(embedding.clone(), freeze=False, padding_idx=0)
        self.attention = Attention(d_model, heads, family, t, causal=False, rotary_len=max_len)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, classes)

    def forward(self, ids):
        padding = ids == 0
        x = self.embedding(ids)
        x = x + self.dropout(self.attention(x, padding))
        return self.classifier((x + self.ffn(x))[:, 0])


class StoryBlock(nn.Module):
    def __init__(self, d_model, heads, d_ff, family, t, dropout):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attention = Attention(d_model, heads, family, t, causal=True)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(self.attention(self.norm1(x)))
        return x + self.dropout(self.ffn(self.norm2(x)))


class StoryModel(nn.Module):
    """A small GPT: learned positions, pre-norm blocks, a tied output layer, as in GPT-2."""

    def __init__(self, vocabulary, d_model, heads, layers, d_ff, max_len, family, t, dropout=0.1):
        super().__init__()
        self.tokens, self.positions = nn.Embedding(vocabulary, d_model), nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(StoryBlock(d_model, heads, d_ff, family, t, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d_model)
        self.apply(self.initialize)

    @staticmethod
    def initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, ids):
        x = self.tokens(ids) + self.positions(torch.arange(ids.shape[1], device=ids.device))
        for block in self.blocks:
            x = block(x)
        return self.norm(x) @ self.tokens.weight.T
