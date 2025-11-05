import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.config import TransformerConfig
from src.models.rope import RoPE


class SelfAttention(nn.Module):
    def __init__(self, config: TransformerConfig, rope: RoPE):
        super().__init__()
        self.qkv_proj = nn.Linear(config.n_embed, 3 * config.n_embed)
        self.o_proj = nn.Linear(config.n_embed, config.n_embed)
        self.o_proj.SCALE = 1

        self.d_model = config.n_embed
        self.n_heads = config.n_heads
        self.d_head = self.d_model // self.n_heads

        self.rope = rope

        with torch.no_grad():
            self.qkv_proj.weight.data.normal_(mean=0.0, std=0.02 / math.sqrt(2))

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(self.d_model, dim=2)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        q, k = self.rope(q, k)

        attn_score = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_score = attn_score.transpose(1, 2).contiguous().view(B, T, C)



        return self.o_proj(attn_score)


class MLP(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.ff1 = nn.Linear(config.n_embed, 4 * config.n_embed)
        self.gelu = nn.GELU(approximate='tanh')
        self.ff2 = nn.Linear(4 * config.n_embed, config.n_embed)
        self.ff2.SCALE = 1

    def forward(self, x):
        x = self.ff1(x)
        x = self.gelu(x)
        x = self.ff2(x)
        return x


class Layer(nn.Module):
    def __init__(self, config: TransformerConfig, rope: RoPE):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embed)
        self.attn = SelfAttention(config, rope)
        self.ln2 = nn.LayerNorm(config.n_embed)
        self.ff = MLP(config)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = x + self.dropout(self.attn(self.ln1(x)))
        x = x + self.dropout(self.ff(self.ln2(x)))
        return x