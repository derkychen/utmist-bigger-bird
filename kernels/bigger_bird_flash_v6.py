"""Bigger Bird sparse prefill kernel, v6: same attention as kernels/bigger_bird_flash.py, faster window loop.

For a query tile [q0, q0 + BM) the window keys [max(front, q0 - W + 1), q0 + BM - 1] split into
  * a lower ramp and the causal diagonal, where per-row masks are needed (about (2 BM) / BN tiles), and
  * the interior [max(front, q0 + BM - W), q0], which every row of the tile attends: no mask, no bounds checks.
The v3 window (16K keys) is ~257 BN=64 tiles per query tile, so ~99% of the window work runs unmasked. Sink and
routed keys are unchanged (masked). The result is the same softmax over the same keys; only the summation order
within the masked edges differs, so outputs match the original kernel to BF16 rounding.

No token_mask; one routing group per `route_chunk` queries as in the original.

`tma=True` loads the interior K/V tiles through TMA tensor descriptors (Hopper / Blackwell); `ws=True` also asks
Triton to warp-specialize that loop (Blackwell). Both change only how the same tiles are fetched and scheduled.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _masked(q, K, V, positions, valid, kvbh, sk0, sk1, sk2, sv0, sv1, sv2, ds, D: tl.constexpr, N,
            SCALE: tl.constexpr, acc, denom, maximum):
    positions = positions.to(tl.int64)
    in_bounds = (positions >= 0) & (positions < N)
    keys = tl.load(K + kvbh * sk0 + positions[None, :] * sk1 + ds[:, None] * sk2,
                   in_bounds[None, :] & (ds[:, None] < D), other=0)
    values = tl.load(V + kvbh * sv0 + positions[:, None] * sv1 + ds[None, :] * sv2,
                     in_bounds[:, None] & (ds[None, :] < D), other=0)
    scores = tl.dot(q, keys) * (SCALE * 1.4426950408889634)
    scores = tl.where(valid & in_bounds[None, :], scores, -float("inf"))
    new_max = tl.maximum(tl.maximum(maximum, tl.max(scores, 1)), -1.0e20)
    alpha = tl.exp2(maximum - new_max)
    p = tl.exp2(scores - new_max[:, None])
    acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), values)
    denom = denom * alpha + tl.sum(p, 1)
    return acc, denom, new_max


@triton.jit
def _attention_v6(Q, K, V, IDX, OUT,
                  sq0, sq1, sq2, sk0, sk1, sk2, sv0, sv1, sv2, si0, si1, si2, so0, so1, so2,
                  N, T, OFFSET,
                  D: tl.constexpr, H: tl.constexpr, GROUPS: tl.constexpr,
                  FRONT: tl.constexpr, WINDOW, ROUTE_K: tl.constexpr, ROUTE_CHUNK,
                  SCALE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                  TMA: tl.constexpr, WS: tl.constexpr, STAGES: tl.constexpr):
    block = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1).to(tl.int64)
    kvbh = (bh // H) * (H // GROUPS) + (bh % H) // GROUPS
    local_qs = block * BM + tl.arange(0, BM)
    qs = local_qs + OFFSET
    q0 = block * BM + OFFSET
    ds = tl.arange(0, BD).to(tl.int64)
    ns = tl.arange(0, BN).to(tl.int64)
    q = tl.load(Q + bh * sq0 + local_qs[:, None] * sq1 + ds[None, :] * sq2,
                (local_qs[:, None] < T) & (ds[None, :] < D), other=0)
    acc = tl.full((BM, BD), 0, tl.float32)
    denom = tl.full((BM,), 0, tl.float32)
    maximum = tl.full((BM,), -1.0e20, tl.float32)
    # Sink.
    for start in range(tl.cdiv(FRONT, BN)):
        pos = start * BN + ns
        valid = (pos[None, :] < FRONT) & (pos[None, :] <= qs[:, None])
        acc, denom, maximum = _masked(q, K, V, pos, valid, kvbh, sk0, sk1, sk2, sv0, sv1, sv2, ds, D, N, SCALE,
                                      acc, denom, maximum)
    # Window: masked lower ramp [lo, full_lo), unmasked interior [full_lo, full_hi), masked rest up to q0 + BM - 1.
    lo = tl.maximum(q0 - WINDOW + 1, FRONT)
    full_lo = tl.maximum(lo, q0 + BM - WINDOW)
    n_full = tl.maximum(q0 + 1 - full_lo, 0) // BN
    full_hi = full_lo + n_full * BN
    for start in range(lo, full_lo, BN):
        pos = start + ns
        valid = ((pos[None, :] < full_lo) & (pos[None, :] <= qs[:, None])
                 & (pos[None, :] >= qs[:, None] - WINDOW + 1))
        acc, denom, maximum = _masked(q, K, V, pos, valid, kvbh, sk0, sk1, sk2, sv0, sv1, sv2, ds, D, N, SCALE,
                                      acc, denom, maximum)
    if TMA:
        kdesc = tl.make_tensor_descriptor(K + kvbh * sk0, shape=[N, BD], strides=[sk1, 1], block_shape=[BN, BD])
        vdesc = tl.make_tensor_descriptor(V + kvbh * sv0, shape=[N, BD], strides=[sv1, 1], block_shape=[BN, BD])
        for start in tl.range(full_lo.to(tl.int32), full_hi.to(tl.int32), BN, num_stages=STAGES, warp_specialize=WS):
            keys = kdesc.load([start, 0])
            values = vdesc.load([start, 0])
            scores = tl.dot(q, tl.trans(keys)) * (SCALE * 1.4426950408889634)
            new_max = tl.maximum(maximum, tl.max(scores, 1))
            alpha = tl.exp2(maximum - new_max)
            p = tl.exp2(scores - new_max[:, None])
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), values)
            denom = denom * alpha + tl.sum(p, 1)
            maximum = new_max
    else:
        kbase = K + kvbh * sk0 + ds[:, None] * sk2
        vbase = V + kvbh * sv0 + ds[None, :] * sv2
        for start in range(full_lo, full_hi, BN):
            pos = start + ns
            keys = tl.load(kbase + pos[None, :] * sk1)
            values = tl.load(vbase + pos[:, None] * sv1)
            scores = tl.dot(q, keys) * (SCALE * 1.4426950408889634)
            new_max = tl.maximum(maximum, tl.max(scores, 1))
            alpha = tl.exp2(maximum - new_max)
            p = tl.exp2(scores - new_max[:, None])
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), values)
            denom = denom * alpha + tl.sum(p, 1)
            maximum = new_max
    for start in range(full_hi, q0 + BM, BN):
        pos = start + ns
        valid = ((pos[None, :] >= FRONT) & (pos[None, :] <= qs[:, None])
                 & (pos[None, :] >= qs[:, None] - WINDOW + 1))
        acc, denom, maximum = _masked(q, K, V, pos, valid, kvbh, sk0, sk1, sk2, sv0, sv1, sv2, ds, D, N, SCALE,
                                      acc, denom, maximum)
    # Routed keys (before every row's window).
    route_group = q0 // ROUTE_CHUNK
    for start in range(tl.cdiv(ROUTE_K, BN)):
        slots = start * BN + ns
        pos = tl.load(IDX + bh * si0 + route_group * si1 + slots * si2, slots < ROUTE_K, other=-1)
        valid = ((slots[None, :] < ROUTE_K) & (pos[None, :] >= FRONT) & (pos[None, :] <= qs[:, None])
                 & (pos[None, :] < qs[:, None] - WINDOW + 1))
        acc, denom, maximum = _masked(q, K, V, pos, valid, kvbh, sk0, sk1, sk2, sv0, sv1, sv2, ds, D, N, SCALE,
                                      acc, denom, maximum)
    out = acc / tl.maximum(denom[:, None], 1.0e-20)
    tl.store(OUT + bh * so0 + local_qs[:, None] * so1 + ds[None, :] * so2, out,
             (local_qs[:, None] < T) & (ds[None, :] < D))


def bigger_bird_flash_v6(q, k, v, indices, *, front=64, window=256, num_heads=32, route_chunk=None, kv_groups=1,
                         scale=1.0, block_m=64, block_n=64, num_warps=4, num_stages=2, token_mask=None,
                         tma=False, ws=False):
    """Drop-in for kernels.bigger_bird_flash.bigger_bird_flash (token_mask must be None)."""
    if token_mask is not None:
        raise ValueError("v6 kernel has no token_mask")
    if not q.is_cuda or q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Triton Bigger Bird requires CUDA FP16/BF16")
    if (k.shape != v.shape or q.ndim != 3 or q.shape[0] != k.shape[0] * kv_groups
            or q.shape[-1] != k.shape[-1] or num_heads % kv_groups):
        raise ValueError("Q [BH,T,D] and K/V [BH/kv_groups,N,D] must have matching heads and dimensions")
    if front < 0 or window < 1:
        raise ValueError("front >= 0 and window >= 1 required")
    bh, t, d = q.shape
    n = k.shape[1]
    offset = n - t
    if offset < 0:
        raise ValueError("Key sequence must be at least as long as query sequence")
    if d != triton.next_power_of_2(d):
        raise ValueError("v6 kernel needs a power-of-two head dim (unmasked interior loads)")
    if indices.ndim == 2:
        indices = indices[:, None, :]
    route_chunk = route_chunk or max(block_m, triton.next_power_of_2(n))
    if route_chunk % block_m or indices.shape[:2] != (bh, triton.cdiv(n, route_chunk)):
        raise ValueError("Routing groups must cover the sequence and align with query tiles")
    indices = indices.contiguous().to(torch.int32)
    if tma:
        if k.stride(-1) != 1 or v.stride(-1) != 1:
            raise ValueError("tma=True needs unit-stride head dim")
        _ensure_allocator()
    out = torch.empty((t, bh, d), dtype=q.dtype, device=q.device).permute(1, 0, 2)
    _attention_v6[(triton.cdiv(t, block_m), bh)](
        q, k, v, indices, out, *q.stride(), *k.stride(), *v.stride(), *indices.stride(), *out.stride(),
        n, t, offset, d, num_heads, kv_groups, min(front, n), window, indices.shape[-1], route_chunk, scale,
        block_m, block_n, d, tma, ws, num_stages, num_warps=num_warps, num_stages=num_stages)
    return out


_ALLOCATOR = False


def _ensure_allocator():
    """Device-side TMA descriptors need a scratch allocator (set once per process)."""
    global _ALLOCATOR
    if not _ALLOCATOR:
        triton.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.int8, device="cuda"))
        _ALLOCATOR = True
