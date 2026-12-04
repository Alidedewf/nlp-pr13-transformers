"""Часть B — упрощённый encoder-only трансформер, реализованный с нуля на PyTorch."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionalEncoding(nn.Module):
    """PE(pos, 2i) = sin(pos / 10000^(2i/d)),  PE(pos, 2i+1) = cos(pos / 10000^(2i/d))."""

    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # не обучается

    def forward(self, x):                      # x: (B, L, d)
        return x + self.pe[:, : x.size(1)]


class LearnablePositionalEncoding(nn.Module):
    """Обучаемые позиционные эмбеддинги (как в BERT)."""

    def __init__(self, d_model, max_len=512):
        super().__init__()
        self.pe = nn.Embedding(max_len, d_model)
        nn.init.normal_(self.pe.weight, std=0.02)

    def forward(self, x):
        pos = torch.arange(x.size(1), device=x.device)
        return x + self.pe(pos).unsqueeze(0)


def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    """Attention(Q,K,V) = softmax(Q K^T / sqrt(d_k)) V.
    q,k,v: (B, h, L, d_k); mask: (B, 1, 1, L), 1 — реальный токен, 0 — паддинг."""
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)          # (B, h, L, L)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    attn = F.softmax(scores, dim=-1)
    if dropout is not None:
        attn = dropout(attn)
    return attn @ v, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model должен делиться на n_heads"
        self.h, self.d_k = n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.last_attn = None

    def _split(self, x):                       # (B, L, d) -> (B, h, L, d_k)
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.d_k).transpose(1, 2)

    def forward(self, x, mask=None):
        q, k, v = self._split(self.w_q(x)), self._split(self.w_k(x)), self._split(self.w_v(x))
        out, attn = scaled_dot_product_attention(q, k, v, mask, self.drop)
        self.last_attn = attn.detach()
        B, _, L, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(B, L, self.h * self.d_k)   # concat голов
        return self.w_o(out)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """MHA -> Add & Norm -> FFN -> Add & Norm (post-norm, как в оригинальной статье)."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.mha = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = self.norm1(x + self.drop(self.mha(x, mask)))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return x


class SimpleTransformerClassifier(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=2, d_ff=256, max_len=128,
                 n_classes=2, dropout=0.1, pos="sin", pool="mean", pretrained_emb=None):
        super().__init__()
        self.d_model, self.pool = d_model, pool
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        if pretrained_emb is not None:          # смешивание с предобученными эмбеддингами
            self.emb.weight.data.copy_(pretrained_emb)
        self.pos = (SinusoidalPositionalEncoding if pos == "sin" else LearnablePositionalEncoding)(
            d_model, max_len)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff, dropout)
                                     for _ in range(n_layers)])
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.Tanh(), nn.Dropout(dropout),
                                  nn.Linear(d_model, n_classes))

    def forward(self, input_ids, attention_mask=None):
        if attention_mask is None:
            attention_mask = (input_ids != 0).long()
        x = self.emb(input_ids) * math.sqrt(self.d_model)
        x = self.drop(self.pos(x))
        mask = attention_mask[:, None, None, :]           # (B,1,1,L) для всех голов и запросов
        for blk in self.blocks:
            x = blk(x, mask)
        if self.pool == "cls":                             # первый токен [CLS]
            h = x[:, 0]
        else:                                              # среднее по реальным токенам
            m = attention_mask.unsqueeze(-1).float()
            h = (x * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(h)
