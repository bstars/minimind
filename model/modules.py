import math
import torch
from torch import nn
import torch.nn.functional as F
from typing import Tuple, List

from model.model_config import MinimindConfig


def precompute_freqs_cis(head_dim: int, max_len: int, rope_base:float=1e6, rope_scaling:dict=None):
    inv_freq = 1.0 / (
        rope_base ** (
            torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
        )
    ) # [head_dim//2,]

    if rope_scaling is not None:
        # TODO: implement yarn for long-context inference
        raise NotImplementedError(
            "TODO: Implement YaRN for long-context inference."
            "Use rope_scaling=None for now."
        )

    attn_factor = 1.0
    position = torch.arange(max_len, dtype=torch.float32) # [max_seq_len]
    angles = torch.outer(position, inv_freq) # [max_seq_legnth, head_dim//2]
    cos = torch.cat([torch.cos(angles), torch.cos(angles)], dim=-1) * attn_factor   # [max_seq_length, head_dim]
    sin = torch.cat([torch.sin(angles), torch.sin(angles)], dim=-1) * attn_factor   # [max_seq_length, head_dim]
    return cos, sin

def rot_half(x):
    dim = x.shape[-1]
    return torch.cat([-x[..., dim//2:], x[..., :dim//2]], dim=-1)

def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim=2):
    """
    :param q: [batch_size, seq_len, num_q_heads, head_dim]
    :param k: [batch_size, seq_len, num_kv_heads, head_dim]
    :param sin, cos: [batch, seq_len, head_dim]

    :return q_rot: same shape as q
    :return k_rot: same shape as k

    [cos  -sin] * [x1] = [cos * x1 - sin * x2] = cos * x + sin * rot_half(x)
    [sin   cos]   [x2]   [cos * x2 + sin * x1]
    """

    _cos = torch.unsqueeze(cos, dim=unsqueeze_dim)  # [batch, seq_len, 1, head_dim]
    _sin = torch.unsqueeze(sin, dim=unsqueeze_dim)  # [batch, seq_len, 1, head_dim]
    q_rot = (q * _cos + rot_half(q) * _sin).to(q.dtype)
    k_rot = (k * _cos + rot_half(k) * _sin).to(k.dtype)
    return q_rot, k_rot

def repeat_kv(x: torch.Tensor, n_rep: int):
    """
    :param x: [batch_size, seq_len, num_kv_heads, head_dim]
    :return: [batch_size, seq_len, num_kv_heads * n_rep, head_dim]
    """
    batch_size, seq_len, num_kv_heads, head_dim = x.shape
    if n_rep == 1: return x
    return x[:, :, :, None, :].expand(
        batch_size, seq_len, num_kv_heads, n_rep, head_dim
    ).reshape(batch_size, seq_len, num_kv_heads * n_rep, head_dim)

class Attention(nn.Module):
    def __init__(self, config: MinimindConfig):
        super().__init__()

        """
        Query heads:    Q0    Q1    Q2    Q3    Q4    Q5    Q6    Q7
                         \    /      \    /      \    /      \    /
        KV heads:          KV0         KV1         KV2         KV3
        """


        self.num_kv_heads = config.num_kv_heads
        self.num_q_heads = config.num_q_heads
        self.n_rep = self.num_q_heads // self.num_kv_heads
        self.head_dim = config.head_dim
        self.input_dim = config.hidden_dim
        self.output_dim = config.hidden_dim
        self.dropout = config.dropout

        self.q_proj = nn.Linear(self.input_dim, self.num_q_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.input_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.input_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_q_heads * self.head_dim, self.output_dim, bias=False)

        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.residual_dropout = nn.Dropout(config.dropout)

        self.flash = hasattr(torch.nn.functional, "scaled_dot_product_attention") and config.flash_attn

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
            pad_mask might or might not be
            attention_mask is not None
            attention_mask should take care of every thing, including padding and causality

        In inference mode:
            past_kv might or might not be None
            pad_mask might or might not be None
            attention_mask should be None
            causality is taken care of by this function

        (Let total_len = seq_len + past_len, past_len=0 when past_kv is None)
        :param x: [batch_size, seq_len, hidden_dim]
        :param position_embedding: (cos, sin), both [batch, seq_len, head_dim]
        :param pask_kv: (k, v), both [batch_size, past_len, num_kv_heads, head_dim]
        :param attention_mask: Only activated in training, [batch_size, seq_len, seq_len]
        :param pad_mask: [batch, past_len + seq_len], assuming input is non-pad
        :param return_cache: bool

        :return output: [batch, past_len + seq_len, hidden_dim]
        :return kv_cache: (k, v), both [batch_size, past_len + seq_len, num_kv_heads, head_dim]
        """
        if self.training: assert (past_kv is None) and (attention_mask is not None)

        batch_size, seq_len, _ = x.shape
        xq = self.q_proj(x).view(batch_size, seq_len, self.num_q_heads, self.head_dim) # [batch_size, seq_len, num_q_heads, head_dim]
        xk = self.k_proj(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim) # [batch_size, seq_len, num_kv_heads, head_dim]
        xv = self.v_proj(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim) # [batch_size, seq_len, num_kv_heads, head_dim]

        xq, xk = self.q_norm(xq), self.k_norm(xk)
        cos, sin = position_embedding
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin, unsqueeze_dim=2)

        if past_kv is not None:
            past_k, past_v = past_kv
            xk = torch.cat([past_k, xk], dim=1) # [batch, past_len+seq_len, num_kv_heads, head_dim]
            xv = torch.cat([past_v, xv], dim=1) # [batch, past_len+seq_len, num_kv_heads, head_dim]
        kv_cache = (xk, xv) if return_cache else None


        xq = xq.transpose(1, 2) # [batch_size, num_q_heads, seq_len, head_dim]
        xk = repeat_kv(xk, self.n_rep).transpose(1, 2)  # [batch_size, num_q_heads, past_len+seq_len, head_dim]
        xv = repeat_kv(xv, self.n_rep).transpose(1, 2)  # [batch_size, num_q_heads, past_len+seq_len, head_dim]

        if self.flash and self.training:
            # 
            # When training, use flash attention if possible
            # xq, xk and xv have the same shape: [batch, num_q_heads, seq_len, head_dim]
            #
            output = F.scaled_dot_product_attention(
                xq, xk, xv,
                attn_mask=attention_mask.unsqueeze(1),  # [B, 1, L, L]
                dropout_p=self.dropout,
                is_causal=False,
            )

        else:
            if self.training:
                #
                # In training mode
                # xq, xk and xv have the same shape: [batch, num_q_heads, seq_len, head_dim]
                # score: [batch, num_query_heads, seq_len, seq_len]
                #

                score = xq @ xk.transpose(-1, -2) / math.sqrt(self.head_dim) # [batch, num_q_heads, seq_len, total_len]
                score = score.masked_fill(~attention_mask.unsqueeze(1), float("-inf")) # [batch, num_q_heads, seq_len, total_len]
                output = self.attn_dropout(F.softmax(score, dim=-1)) @ xv # [batch, num_query_heads, seq_len, head_dim]

            else:
                #
                # In inference mode
                # xq: [batch, num_q_heads, seq_len, head_dim]
                # xk: [batch, num_q_heads, past_len + seq_len, head_dim]
                # xv: [batch, num_q_heads, past_len + seq_len, head_dim]
                #
                score = xq @ xk.transpose(-1, -2) / math.sqrt(self.head_dim) # [batch, num_query_heads, seq_len, past_len + seq_len]
                score[..., -seq_len:] += torch.full([seq_len, seq_len], float("-inf"), device=score.device).triu(1) # causal

                if pad_mask is not None:
                    padding = pad_mask.to(device=score.device, dtype=torch.bool)
                    score = score.masked_fill(padding[:, None, None, :], float("-inf"))
                output = self.attn_dropout(F.softmax(score, dim=-1)) @ xv # [batch, num_query_heads, seq_len, head_dim]

        output = output.transpose(1,2).reshape(batch_size, seq_len, -1) # [batch_size, seq_len, num_query_heads * head_dim]
        output = self.residual_dropout(self.o_proj(output)) # [batch_size, seq_len, hidden_dim]
        return output, kv_cache




class FeedForward(nn.Module):
    def __init__(self, config: MinimindConfig):
        super().__init__()

        self.gate_proj = nn.Linear(config.hidden_dim, config.intermediate_dim, bias=False)
        self.up_proj = nn.Linear(config.hidden_dim, config.intermediate_dim, bias=False)
        self.down_proj = nn.Linear(config.intermediate_dim, config.hidden_dim, bias=False)
        self.act_fun = nn.SiLU()
        self.aux_loss = None

    def forward(self, x: torch.Tensor, pad_mask=None):
        self.aux_loss = x.new_zeros(1).squeeze()
        return self.down_proj(
            self.act_fun(self.gate_proj(x))
            * 
            self.up_proj(x)
        )

class MoEFeedForward(nn.Module):
    def __init__(self, config: MinimindConfig):
        super().__init__()
        self.num_experts_per_token = config.num_experts_per_token
        self.num_experts = config.num_experts
        self.gate = nn.Linear(config.hidden_dim, config.num_experts, bias=False)
        self.experts = nn.ModuleList([
            FeedForward(config) for _ in range(config.num_experts)
        ])
        self.aux_loss = None

    def forward(self, x, pad_mask=None):
        """
        :param x: [batch, seq_len, hidden_dim]
        """
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.reshape(-1, hidden_dim) # [batch*seq_len, hidden_dim]
        soft_weights = F.softmax(self.gate(x_flat), dim=-1) # [batch*seq_len, num_experts]
        topk_weight, topk_idx = torch.topk(soft_weights, k=self.num_experts_per_token, dim=-1, sorted=False) # [batch_size*seq_len, num_expert_per_token]
        topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)

        y = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            mask = (topk_idx == i)
            token_idx = mask.any(dim=-1).nonzero().flatten() # [num_token,]

            if token_idx.numel() > 0:
                # expert is used
                weight = topk_weight[mask].view(-1, 1) # [num_token]
                y.index_add_(
                    0, 
                    token_idx, 
                    (expert(x_flat[token_idx]) * weight).to(y.dtype)
                )

            elif self.training:
                # if expert is not used, make the expert's parameters to have 0 gradient instead of none
                y[0, 0] += 0 * sum(p.sum() for p in expert.parameters())

        # aux loss
        if self.training:
            valid = (~pad_mask).reshape(-1).bool()
            aux_topk_idx = topk_idx[valid] # [num_valid_token, num_expert_per_token]
            aux_soft_weights = soft_weights[valid] # [num_valid_token, num_experts]
            expert_counts = torch.bincount(aux_topk_idx.reshape(-1), minlength=self.num_experts).to(soft_weights.dtype)
            load = expert_counts / aux_topk_idx.numel()
            self.aux_loss = (load * aux_soft_weights.mean(0)).sum() * self.num_experts
        else:
            self.aux_loss = soft_weights.new_zeros(1).squeeze()
        return y.view(batch_size, seq_len, hidden_dim)
    