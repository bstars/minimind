import math
import torch
from torch import nn
import torch.nn.functional as F
import einops
from typing import Tuple, List


from model.model_config import MinimindConfig
from model.modules import precompute_freqs_cis, Attention, FeedForward, MoEFeedForward

class MinimindBlock(nn.Module):
    def __init__(self, config: MinimindConfig):
        super().__init__()

        self.attn = Attention(config)
        self.norm1 = nn.RMSNorm(config.hidden_dim, eps=config.rms_norm_eps)
        self.norm2 = nn.RMSNorm(config.hidden_dim, eps=config.rms_norm_eps)

        self.mlp = MoEFeedForward(config) if config.use_moe else FeedForward(config)

    def forward(
        self, 
        x: torch.Tensor,
        position_embedding: Tuple[torch.Tensor, torch.Tensor],
        past_kv: Tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        pad_mask: torch.Tensor | None = None,
        return_cache: bool = True
    ):
        """
        In training mode:
            past_kv should be None
            pad_mask should not be None (used for MLP aux_loss)
            attention_mask is not None
            attention_mask should take care of every thing, including padding and causality

        In inference mode:
            past_kv might or might not be None
            pad_mask might or might not be None
            attention mask should be None
            causality is taken case of by attention

        (Let total_len = seq_len + past_len, past_len=0 when past_kv is None)
        :param x: [batch_size, seq_len, hidden_dim]
        :param position_embedding: (cos, sin), both [batch, seq_len, head_dim]
        :param pask_kv: (k, v), both [batch_size, past_len, num_kv_heads, head_dim]
        :param attention_mask: Only activated in training, [batch_size, seq_len, seq_len]
        :param pad_mask: [batch, past_len + seq_len], assuming input is non-pad

        :return x: [batch, past_len + seq_len, hidden_dim]
        :return kv_cache: (k, v), both [batch_size, past_len + seq_len, num_kv_heads, head_dim]
        """

        residual = x
        x, kv_cache = self.attn(
            self.norm1(x),
            position_embedding,
            past_kv,
            attention_mask,
            pad_mask,
            return_cache
        )
        x += residual

        x = x + self.mlp(self.norm2(x), pad_mask)
        return x, kv_cache


class MinimindModel(nn.Module):
    def __init__(self, config: MinimindConfig):
        super().__init__()

        self.word_embedding = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.layers = nn.ModuleList([
            MinimindBlock(config) for _ in range(config.num_hidden_layers)
        ])
        self.norm = nn.RMSNorm(config.hidden_dim, eps=config.rms_norm_eps)
        cos, sin = precompute_freqs_cis(
            head_dim=config.head_dim,
            max_len=config.max_position_embeddings,
            rope_base=config.rope_theta,
            rope_scaling=config.rope_scaling
        )        
        self.register_buffer("cos", cos, persistent=False) # [max_len, head_dim]
        self.register_buffer("sin", sin, persistent=False) # [max_len, head_dim]

    def forward(
        self, 
        input_ids: torch.Tensor,
        position_idx: torch.Tensor,
        past_kv: List[tuple[torch.Tensor, torch.Tensor] | None],
        attention_mask: torch.Tensor | None = None,
        pad_mask: torch.Tensor | None = None,
        return_cache: bool = True
    ):
        """
        In training mode:
            past_kv should be list of None
            pad_mask should not be None (used for MLP aux_loss)
            attention_mask is not None
            attention_mask should take care of every thing, including padding and causality

        In inference mode:
            past_kv might or might not be list of None
            pad_mask might or might not be None
            attention mask should be None
            causality is taken case of by attention

        :param input_ids: [batch, seq_len]
        :param position_idx: [batch, seq_len]
        :param past_kv: [(k1,v1), (k2,v2), ... ] 
            ki: [batch_size, past_seq_len, head_dim]
            vi: [batch_size, past_seq_len, head_dim]
        :param attention_mask: [batch_size, seq_len, seq_len]
        :param pad_mask: [batch_size, seq_len]
        
        :return x: [batch, seq_len, hidden_dim]
        :return kv_cache: [None, None, ....] or [(ki,vi)]
            ki: [batch_size, past_len + seq_len, num_kv_heads, head_dim]
            vi: [batch_size, past_len + seq_len, num_kv_heads, head_dim]

        """

        assert len(past_kv) == len(self.layers)

        x = self.word_embedding(input_ids) # [batch, seq_len, hidden_dim]
        cos = self.cos[position_idx] # [batch, seq_len, head_dim]
        sin = self.sin[position_idx] # [batch, seq_len, head_dim]
        position_embedding = (cos, sin)

        kv_cache = []
        aux_loss = 0.
        for layer, past_kv_layer in zip(self.layers, past_kv):
            x, kv_cache_layer = layer(x, position_embedding, past_kv_layer, attention_mask, pad_mask, return_cache)
            kv_cache.append(kv_cache_layer)
            aux_loss += layer.mlp.aux_loss

        x = self.norm(x)
        return x, kv_cache, aux_loss

class MinimindCausalLLM(nn.Module):
    def __init__(self, config:MinimindConfig):
        super().__init__()
        self.config = config
        self.model = MinimindModel(self.config)
        self.llm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.llm_head.weight = self.model.word_embedding.weight

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, 
        input_ids: torch.Tensor,
        position_idx: torch.Tensor,
        past_kv: List[tuple[torch.Tensor, torch.Tensor] | None],
        attention_mask: torch.Tensor | None = None,
        pad_mask: torch.Tensor | None = None,
        return_cache: bool = True,
        logits_to_keep: int = 0
    ):
        """
        In training mode:
            past_kv should be list of None
            pad_mask should not be None (used for MLP aux_loss)
            attention_mask is not None
            attention_mask should take care of every thing, including padding and causality

        In inference mode:
            past_kv might or might not be list of None
            pad_mask might or might not be None
            attention mask should be None
            causality is taken case of by attention

        :param input_ids: [batch, seq_len]
        :param position_idx: [batch, seq_len]
        :param past_kv: [(k1,v1), (k2,v2), ... ] 
            ki: [batch_size, past_seq_len, head_dim]
            vi: [batch_size, past_seq_len, head_dim]
        :param attention_mask: [batch_size, seq_len, seq_len]
        :param pad_mask: [batch_size, seq_len]
        
        :return logits: [batch, logits_to_keep, vocab_size], (0 means all logits)
        :return kv_cache: [None, None, ....] or [(ki,vi)]
            ki: [batch_size, past_len + seq_len, num_kv_heads, head_dim]
            vi: [batch_size, past_len + seq_len, num_kv_heads, head_dim]

        """

        x, kv_cache_new, aux_loss = self.model(input_ids, position_idx, past_kv, attention_mask, pad_mask, return_cache)
        logits = self.llm_head(x)
        return logits[:, -logits_to_keep:, :], kv_cache_new, aux_loss

if __name__ == "__main__":
    device = "cuda:0"
    config = MinimindConfig()
    model = MinimindModel(config).to(device)
    model.train()

    batch_size = 3
    seq_len = 6
    input_ids = torch.randint(0, 100, size=(batch_size, seq_len)).to(device)
    position_idx = torch.arange(seq_len).unsqueeze(0).repeat(batch_size, 1).to(device).tril()
    attention_mask = torch.ones([batch_size, seq_len, seq_len], dtype=torch.bool).to(device)
    pad_mask = torch.zeros_like(position_idx, dtype=torch.bool)
    kv_cache = [None] * config.num_hidden_layers


    model(input_ids, position_idx, kv_cache, attention_mask, pad_mask, True)

    x, kv_cache_new, aux_loss = model(input_ids, position_idx, kv_cache, attention_mask, pad_mask, True)
    for (k, v) in kv_cache_new:
        print(k.shape, v.shape)

