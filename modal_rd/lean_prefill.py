"""Memory-lean, layer-by-layer prefill for multi-million-token prompts on one GPU (BUDGET_RD.md, stage C).

Same math as the HF forward with RDAttention installed (plus modal_rd.mlp_chunk, inplace_residual and cpu_embed), but
only one full-length residual stream and one layer's Q / K / V / attention output are live at a time:
  * input norm + Q/K/V projections + RoPE run in `chunk`-token slices straight into [n, heads, d] buffers (the HF
    layout), so the full-length norm output is never materialised;
  * the attention runs once over the whole layer: the Bigger Bird sparse kernel (`RDAttention.sparse_prefill`, with
    the length-dependent window when `window_pow` is set) or, for the dense baseline, causal SDPA without a cache;
  * o_proj + the residual add, then post-norm + MLP + the residual add, run in slices in place;
  * with `kv_evict`, each layer's K/V is cut to sink + window + kept keys right after its attention
    (`RDAttention.evict`), so the cache that decode reads stays ~33K keys per layer for v3.
Activations: ~29 KB per token (BF16 residual + Q + K + V + attention output) against ~50 KB for the HF path, so a
4M-token prompt fits on one B200 (~135 GB peak with the weights), and dense single-pass prefill fits too.
"""
import time

import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer
from transformers.models.llama.modeling_llama import rotate_half


def _rope(x, cos, sin):
    """x [c, heads, d]; cos / sin [c, d] (BF16, as HF's rotary embedding returns them)."""
    return x * cos[:, None] + rotate_half(x) * sin[:, None]


def _cache(model):
    cache = DynamicCache(config=model.config)
    while len(cache.layers) < model.config.num_hidden_layers:
        cache.layers.append(DynamicLayer())
    return cache


@torch.inference_mode()
def lean_prefill(model, ids, *, chunk=65536, dense=False, last=1):
    """Prefill `ids` [1, n]. Returns (cache with the evicted K/V per layer, or None; FP32 logits of the last position
    [vocab], or of the last `last` positions [last, vocab] when last > 1; prefill seconds). Sparse layers must use
    `kv_evict` (a full sparse-prefilled cache is not kept)."""
    n = ids.shape[1]
    layers = model.model.layers
    attn0 = layers[0].self_attn
    evict = not dense and attn0.kv_evict
    if not dense and not evict:
        raise ValueError("lean_prefill keeps no full cache: use dense=True or a kv_evict arm")
    hidden = model.config.hidden_size
    dev, dt = model.lm_head.weight.device, model.lm_head.weight.dtype
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    h = torch.empty(n, hidden, device=dev, dtype=dt)
    cos = torch.empty(n, attn0.head_dim, device=dev, dtype=dt)
    sin = torch.empty_like(cos)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        h[s:e] = model.model.embed_tokens(ids[:, s:e])[0]
        c, si = model.model.rotary_emb(h[None, s:e], torch.arange(s, e, device=dev)[None])
        cos[s:e], sin[s:e] = c[0], si[0]
    cache = _cache(model) if evict else None
    for layer in layers:
        attn = layer.self_attn
        H, Hk, d = attn.num_heads, attn.num_kv_heads, attn.head_dim
        qb = torch.empty(n, H, d, device=dev, dtype=dt)
        kb = torch.empty(n, Hk, d, device=dev, dtype=dt)
        vb = torch.empty(n, Hk, d, device=dev, dtype=dt)
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            x = layer.input_layernorm(h[None, s:e])[0]
            qb[s:e] = _rope(attn.q_proj(x).view(e - s, H, d), cos[s:e], sin[s:e])
            kb[s:e] = _rope(attn.k_proj(x).view(e - s, Hk, d), cos[s:e], sin[s:e])
            vb[s:e] = attn.v_proj(x).view(e - s, Hk, d)
            del x
        q, k, v = qb.permute(1, 0, 2)[None], kb.permute(1, 0, 2)[None], vb.permute(1, 0, 2)[None]
        if dense:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=attn.scaling, enable_gqa=True)
        else:
            w0 = attn.window
            if attn.window_pow:
                attn.window = attn.scaled_window(n)
            try:
                out = attn.sparse_prefill(q, k, v)
                attn.evict(cache, q, k, v)
            finally:
                attn.window = w0
        del q, k, v, qb, kb, vb
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            h[s:e] += attn.o_proj(out[0, :, s:e].transpose(0, 1).reshape(e - s, H * d))
        del out
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            h[s:e] += layer.mlp(layer.post_attention_layernorm(h[None, s:e]))[0]
    logits = model.lm_head(model.model.norm(h[None, n - last:]))[0].float()
    logits = logits[-1] if last == 1 else logits
    torch.cuda.synchronize()
    return cache, logits, time.perf_counter() - t0
