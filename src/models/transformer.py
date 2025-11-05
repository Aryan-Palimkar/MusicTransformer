import torch
import torch.nn as nn
import torch.nn.functional as F
from src.config import TransformerConfig
from src.models.components import Layer
from src.models.rope import RoPE

class MusicTransformer(nn.Module):
    def __init__(self, config: TransformerConfig, tokenizer=None):
        super().__init__()

        self.config = config
        
        # If tokenizer is provided, get pad_id from it
        if tokenizer is not None:
            self.pad_id = tokenizer.special_tokens_ids[0]
        else:
            self.pad_id = 0  # Default pad_id

        head_dim = config.n_embed // config.n_heads
        rope = RoPE(head_dim, config.block_size)

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embed),
            h = nn.ModuleList([Layer(config, rope) for _ in range(config.n_layers)]),
            ln_final = nn.LayerNorm(config.n_embed)
        ))

        self.lm_head = nn.Linear(config.n_embed, config.vocab_size)

        self.lm_head.weight = self.transformer.wte.weight

        self.apply(self.init_weights)

    def init_weights(self, module):
        std = 0.02
        if isinstance(module, nn.Linear):
            if hasattr(module, 'SCALE'):
                std *= (2 * self.config.n_layers) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
        

    def forward(self, x, targets = None):
        B, T = x.size()
        assert T <= self.config.block_size, "cannot exceed block size"

        x = self.transformer.wte(x)

        for block in self.transformer.h:
            x = block(x)

        x = self.transformer.ln_final(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=self.pad_id, label_smoothing=0.01)

        return logits, loss