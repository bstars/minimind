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
        self.dropout = nn.Dropout(config.dropout)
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
        
        """

        pass