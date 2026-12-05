import torch
import torch.nn as nn
from transformers.models.bart.modeling_bart import BartAttention

from patches.original_patches.patched_model import bart_key_padding_mask, classification_forward
from sparse_attn_utils import (
    dense_self_attention,
    sdpa_head_shared_or_none,
    sparse_attention_head_shared,
    token_mask_1d,
)


def _effective_num_blocks(num_blocks: int, seq_len: int, block_size: int) -> int:
    n_blocks_k = max(1, seq_len // block_size)
    return min(num_blocks, max(2, n_blocks_k // 2))


class PBSAttention(BartAttention):
    def __init__(self, base_attn: BartAttention, block_size: int = 32, num_blocks: int = 4, use_triton: bool = True):
        super().__init__(
            embed_dim=base_attn.embed_dim,
            num_heads=base_attn.num_heads,
            dropout=base_attn.dropout.p if isinstance(base_attn.dropout, nn.Dropout) else float(base_attn.dropout),
            is_decoder=base_attn.is_decoder,
            bias=base_attn.k_proj.bias is not None,
        )
        self.q_proj.load_state_dict(base_attn.q_proj.state_dict())
        self.k_proj.load_state_dict(base_attn.k_proj.state_dict())
        self.v_proj.load_state_dict(base_attn.v_proj.state_dict())
        self.out_proj.load_state_dict(base_attn.out_proj.state_dict())
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.use_triton = use_triton

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        key_value_states=None,
        past_key_value=None,
        attention_mask=None,
        layer_head_mask=None,
        output_attentions=False,
        use_cache=False,
        **kwargs,
    ):
        attention_mask = bart_key_padding_mask(attention_mask)
        is_cross_attention = key_value_states is not None
        bsz, tgt_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states) * (self.head_dim ** -0.5)
        if is_cross_attention:
            key_states = self._shape(self.k_proj(key_value_states), -1, bsz)
            value_states = self._shape(self.v_proj(key_value_states), -1, bsz)
        else:
            key_states = self._shape(self.k_proj(hidden_states), -1, bsz)
            value_states = self._shape(self.v_proj(hidden_states), -1, bsz)

        BH = bsz * self.num_heads
        Q = self._shape(query_states, tgt_len, bsz).reshape(BH, tgt_len, self.head_dim)
        K = key_states.reshape(BH, -1, self.head_dim)
        V = value_states.reshape(BH, -1, self.head_dim)
        src_len = K.size(1)
        M_blocks = _effective_num_blocks(self.num_blocks, src_len, self.block_size)
        token_mask = token_mask_1d(attention_mask, bsz, src_len, Q.device)

        if src_len <= self.block_size * M_blocks:
            out = dense_self_attention(
                Q, K, V, attention_mask, bsz, self.num_heads, self.dropout, self.training
            )
        else:
            n_blocks_k = src_len // self.block_size
            usable_src = n_blocks_k * self.block_size
            keys = K[:, :usable_src].reshape(BH, n_blocks_k, self.block_size, self.head_dim)
            query_pool = Q.mean(dim=1)
            if token_mask is None:
                key_means = keys.mean(dim=2)
            else:
                valid = token_mask.repeat_interleave(self.num_heads, dim=0)
                block_valid = valid[:, :usable_src].reshape(BH, n_blocks_k, self.block_size)
                counts = block_valid.sum(dim=-1)
                sums = keys.masked_fill(~block_valid.unsqueeze(-1), 0).sum(dim=2)
                key_means = sums / counts.clamp_min(1).unsqueeze(-1)
                if tgt_len == src_len:
                    query_pool = Q.masked_fill(~valid.unsqueeze(-1), 0).sum(dim=1)
                    query_pool = query_pool / valid.sum(dim=1, keepdim=True).clamp_min(1)
            block_scores = torch.bmm(query_pool.unsqueeze(1), key_means.transpose(1, 2)).squeeze(1)
            if token_mask is not None:
                block_scores = block_scores.masked_fill(counts == 0, -torch.inf)
            M = min(M_blocks, n_blocks_k)
            _, top_blocks = torch.topk(block_scores, k=M, dim=-1)

            offs = torch.arange(self.block_size, device=Q.device)
            base = top_blocks.unsqueeze(-1) * self.block_size
            top_idx = (base.unsqueeze(-1) + offs.view(1, 1, -1)).reshape(BH, M * self.block_size)
            top_idx, _ = torch.sort(top_idx, dim=-1)

            out = sdpa_head_shared_or_none(
                Q, K, V, top_idx, attention_mask, bsz, self.num_heads,
                self.use_triton, self.training,
            )
            if out is None:
                out = sparse_attention_head_shared(
                    Q, K, V, top_idx, self.dropout, self.training, token_mask, bsz, self.num_heads
                )

        attn_output = out.view(bsz, self.num_heads, tgt_len, self.head_dim).transpose(1, 2).reshape(
            bsz, tgt_len, self.embed_dim
        )
        attn_output = self.out_proj(attn_output)
        return (attn_output, None)


def patch_bart(model: nn.Module, block_size: int = 32, num_blocks: int = 4, use_triton: bool = True):
    def _recurse(module: nn.Module):
        for name, child in list(module.named_children()):
            if isinstance(child, BartAttention):
                if getattr(child, "is_decoder", False):
                    continue
                setattr(module, name, PBSAttention(child, block_size, num_blocks, use_triton=use_triton))
            else:
                _recurse(child)

    _recurse(model)


class PatchedModel(nn.Module):
    def __init__(self, base_model, block_size=32, num_blocks=4, use_triton=True):
        super().__init__()
        self.model = base_model
        self.use_triton = use_triton
        patch_bart(self.model, block_size=block_size, num_blocks=num_blocks, use_triton=use_triton)

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        return classification_forward(self.model, input_ids, attention_mask, labels, **kwargs)

    @property
    def config(self):
        return self.model.config

    def gradient_checkpointing_enable(self, **kwargs):
        if hasattr(self.model, "gradient_checkpointing_enable"):
            return self.model.gradient_checkpointing_enable(**kwargs)

    def gradient_checkpointing_disable(self):
        if hasattr(self.model, "gradient_checkpointing_disable"):
            return self.model.gradient_checkpointing_disable()

    @property
    def supports_gradient_checkpointing(self):
        return getattr(self.model, "supports_gradient_checkpointing", True)
