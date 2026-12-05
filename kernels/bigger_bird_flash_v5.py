"""Bigger Bird v5 prefill kernel: bigger_bird_flash plus a block-pyramid summary branch (R&D, modal_rd/BUDGET_RD.md).

Same joint softmax over sink + causal window + routed keys as kernels/bigger_bird_flash.py (kept unchanged so
its hash gates still hold), plus summary slots for the far region [front, wstart) of each query tile:

  * wstart = front + 64 * floor((tile's first query - window + 1 - front) / 64): the window is extended back to a
    64-token boundary (at most 127 extra exact keys), so the far region is a whole number of base blocks.
  * Going back from wstart, level l uses aligned blocks of 64 * 2^l tokens, at most m + 1 of them, stopping at
    E_{l+1} = floor((E_l - m 2^l) / 2^{l+1}) 2^{l+1} (aligned for the next level): O(m log n) slots per tile.
  * A slot enters the softmax as one key: logit q . mean(K) * scale + ln(count), value mean(V).
  * `exclude=True`: a slot's sums leave out the routed 64-token blocks inside it (routes must be whole aligned
    64-token blocks, as `route_mode="chunk"` produces), so no token is counted twice.

Sums come from a pyramid of fp32 block sums [Hkv, sum_l floor(nbk / 2^l), D], level 0 = the nbk base blocks.
"""
import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


@triton.jit
def _step(q, kp, vp, positions, valid, bh, sk0, sk1, sk2, sv0, sv1, sv2,
          ds, D: tl.constexpr, N, SCALE: tl.constexpr, acc, denom, maximum):
    positions = positions.to(tl.int64)
    in_bounds = (positions >= 0) & (positions < N)
    keys = tl.load(kp + bh * sk0 + positions[None, :] * sk1 + ds[:, None] * sk2,
                   in_bounds[None, :] & (ds[:, None] < D), other=0)
    values = tl.load(vp + bh * sv0 + positions[:, None] * sv1 + ds[None, :] * sv2,
                     in_bounds[:, None] & (ds[None, :] < D), other=0)
    scores = tl.dot(q, keys) * (SCALE * 1.4426950408889634)
    scores = tl.where(valid & in_bounds[None, :], scores, -float("inf"))
    new_max = tl.maximum(maximum, tl.max(scores, 1))
    new_max = tl.maximum(new_max, -1.0e20)
    alpha = tl.exp2(maximum - new_max)
    probabilities = tl.exp2(scores - new_max[:, None])
    acc = acc * alpha[:, None] + tl.dot(probabilities.to(q.dtype), values)
    denom = denom * alpha + tl.sum(probabilities, 1)
    return acc, denom, new_max


@triton.jit
def _attention(Q, K, V, IDX, OUT, SK, SV,
               sq0, sq1, sq2, sk0, sk1, sk2, sv0, sv1, sv2, si0, si1, si2, so0, so1, so2,
               ss0, ss1, ss2,
               N, T, OFFSET, NBK, NLEV,
               D: tl.constexpr, H: tl.constexpr, GROUPS: tl.constexpr,
               FRONT: tl.constexpr, WINDOW, ROUTE_K: tl.constexpr, ROUTE_CHUNK,
               SCALE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
               HAS_SUM: tl.constexpr, SUM_M: tl.constexpr, EXCL: tl.constexpr, RB: tl.constexpr):
    block = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1).to(tl.int64)
    kvbh = (bh // H) * (H // GROUPS) + (bh % H) // GROUPS
    local_qs = block * BM + tl.arange(0, BM)
    qs = local_qs + OFFSET
    ds = tl.arange(0, BD).to(tl.int64)
    ns = tl.arange(0, BN).to(tl.int64)
    q = tl.load(Q + bh * sq0 + local_qs[:, None] * sq1 + ds[None, :] * sq2,
                (local_qs[:, None] < T) & (ds[None, :] < D), other=0)
    acc = tl.full((BM, BD), 0, tl.float32)
    denom = tl.full((BM,), 0, tl.float32)
    maximum = tl.full((BM,), -1.0e20, tl.float32)
    for start in range(tl.cdiv(FRONT, BN)):
        pos = start * BN + ns
        valid = (pos[None, :] < FRONT) & (pos[None, :] <= qs[:, None])
        acc, denom, maximum = _step(q, K, V, pos, valid, kvbh, sk0, sk1, sk2, sv0, sv1, sv2,
                                    ds, D, N, SCALE, acc, denom, maximum)
    first = block * BM + OFFSET
    if HAS_SUM:
        e0 = tl.maximum(first - WINDOW + 1 - FRONT, 0) // 64           # far region = e0 base blocks
        wstart = FRONT + e0 * 64
        local_start = wstart
        nwin = tl.cdiv(WINDOW + BM - 1 + 64, BN)
    else:
        e0 = first * 0
        wstart = tl.maximum(0, first - WINDOW + 1)
        local_start = wstart
        nwin = tl.cdiv(WINDOW + BM - 1, BN)
    for start in range(nwin):
        pos = local_start + start * BN + ns
        if HAS_SUM:
            valid = (pos[None, :] >= FRONT) & (pos[None, :] <= qs[:, None]) & (pos[None, :] >= wstart)
        else:
            valid = ((pos[None, :] >= FRONT) & (pos[None, :] <= qs[:, None])
                     & (pos[None, :] >= qs[:, None] - WINDOW + 1))
        acc, denom, maximum = _step(q, K, V, pos, valid, kvbh, sk0, sk1, sk2, sv0, sv1, sv2,
                                    ds, D, N, SCALE, acc, denom, maximum)
    route_group = first // ROUTE_CHUNK
    for start in range(tl.cdiv(ROUTE_K, BN)):
        slots = start * BN + ns
        pos = tl.load(IDX + bh * si0 + route_group * si1 + slots * si2, slots < ROUTE_K, other=-1)
        if HAS_SUM:
            valid = ((slots[None, :] < ROUTE_K) & (pos[None, :] >= FRONT) & (pos[None, :] <= qs[:, None])
                     & (pos[None, :] < wstart))
        else:
            valid = ((slots[None, :] < ROUTE_K) & (pos[None, :] >= FRONT) & (pos[None, :] <= qs[:, None])
                     & (pos[None, :] < qs[:, None] - WINDOW + 1))
        acc, denom, maximum = _step(q, K, V, pos, valid, kvbh, sk0, sk1, sk2, sv0, sv1, sv2,
                                    ds, D, N, SCALE, acc, denom, maximum)
    if HAS_SUM:
        if EXCL:
            # Routed base blocks of this route group (routes are whole 64-token runs; first token of each run).
            rj = tl.arange(0, RB).to(tl.int64)
            rpos = tl.load(IDX + bh * si0 + route_group * si1 + rj * 64 * si2, rj * 64 < ROUTE_K, other=-1)
            rpos = rpos.to(tl.int64)
            rblk = tl.where((rpos >= FRONT) & (rpos < wstart), (rpos - FRONT) // 64, -1)
            rk = tl.load(SK + kvbh * ss0 + rblk[:, None] * ss1 + ds[None, :] * ss2,
                         (rblk[:, None] >= 0) & (ds[None, :] < D), other=0.0)                 # [RB, BD] fp32
            rv = tl.load(SV + kvbh * ss0 + rblk[:, None] * ss1 + ds[None, :] * ss2,
                         (rblk[:, None] >= 0) & (ds[None, :] < D), other=0.0)
        E = e0.to(tl.int64)
        off = E * 0
        nl = (E * 0 + NBK).to(tl.int64)
        size = E * 0 + 1
        for lvl in range(NLEV):
            t = E - SUM_M * size
            En = (tl.maximum(t, 0) // (2 * size)) * (2 * size)
            bidx = E // size - 1 - ns                                                            # [BN]
            ok = (ns <= SUM_M) & (bidx >= 0) & (bidx * size >= En)
            row = off + tl.where(ok, bidx, 0)
            ksum = tl.load(SK + kvbh * ss0 + row[:, None] * ss1 + ds[None, :] * ss2,
                           ok[:, None] & (ds[None, :] < D), other=0.0)                         # [BN, BD]
            vsum = tl.load(SV + kvbh * ss0 + row[:, None] * ss1 + ds[None, :] * ss2,
                           ok[:, None] & (ds[None, :] < D), other=0.0)
            cnt = tl.where(ok, size * 64, 0).to(tl.float32)
            if EXCL:
                lo = bidx * size
                match = ((rblk[None, :] >= lo[:, None]) & (rblk[None, :] < lo[:, None] + size)
                         & ok[:, None]).to(tl.float32)                                         # [BN, RB]
                ksum = ksum - tl.dot(match, rk, input_precision="tf32")
                vsum = vsum - tl.dot(match, rv, input_precision="tf32")
                cnt = cnt - tl.sum(match, 1) * 64
            live = ok & (cnt > 0.5)
            c = tl.maximum(cnt, 1.0)
            kbar = (ksum / c[:, None]).to(q.dtype)
            vbar = (vsum / c[:, None]).to(q.dtype)
            scores = tl.dot(q, tl.trans(kbar)) * (SCALE * 1.4426950408889634) + tl.log2(c)[None, :]
            scores = tl.where(live[None, :], scores, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(scores, 1))
            new_max = tl.maximum(new_max, -1.0e20)
            alpha = tl.exp2(maximum - new_max)
            probabilities = tl.exp2(scores - new_max[:, None])
            acc = acc * alpha[:, None] + tl.dot(probabilities.to(q.dtype), vbar)
            denom = denom * alpha + tl.sum(probabilities, 1)
            maximum = new_max
            E = En
            off = off + nl
            nl = nl // 2
            size = size * 2
    out = acc / tl.maximum(denom[:, None], 1.0e-20)
    tl.store(OUT + bh * so0 + local_qs[:, None] * so1 + ds[None, :] * so2, out,
             (local_qs[:, None] < T) & (ds[None, :] < D))


def build_pyramid(k, v, front, nbk=None):
    """fp32 block-sum pyramids for K and V [Hkv, n, D] over [front, front + 64 * nbk). Returns (sk, sv, nbk, nlev)."""
    hk, n, d = k.shape
    nbk = (n - front) // 64 if nbk is None else nbk
    out = []
    for x in (k, v):
        lv = [x[:, front:front + nbk * 64].reshape(hk, nbk, 64, d).sum(2, dtype=torch.float32)]
        while lv[-1].shape[1] >= 2:
            p = lv[-1]
            m = p.shape[1] // 2
            lv.append(p[:, :2 * m].reshape(hk, m, 2, d).sum(2))
        out.append(torch.cat(lv, 1).contiguous())
    return out[0], out[1], nbk, len(lv)


def bigger_bird_flash_v5(q, k, v, indices, *, front=64, window=256, num_heads=32, route_chunk=None, kv_groups=1,
                         scale=1.0, summary=None, summary_m=62, exclude=False,
                         block_m=64, block_n=64, num_warps=4, num_stages=2):
    """Q [BH,T,D], K/V [BH/kv_groups,N,D]; route indices [BH,G,K] (-1 = empty). `summary` = build_pyramid(...) or None."""
    if not q.is_cuda or q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Triton Bigger Bird requires CUDA FP16/BF16")
    bh, t, d = q.shape
    n = k.shape[1]
    offset = n - t
    if indices.ndim == 2:
        indices = indices[:, None, :]
    route_chunk = route_chunk or max(block_m, triton.next_power_of_2(n))
    if route_chunk % block_m or indices.shape[:2] != (bh, triton.cdiv(n, route_chunk)):
        raise ValueError("Routing groups must cover the sequence and align with query tiles")
    if summary is not None and (block_m != 64 or summary_m + 1 > block_n or front % 64):
        raise ValueError("summaries need block_m = 64, summary_m < block_n and a 64-aligned front")
    indices = indices.contiguous().to(torch.int32)
    out = torch.empty((t, bh, d), dtype=q.dtype, device=q.device).permute(1, 0, 2)
    if summary is None:
        sk = sv = torch.zeros(1, 1, 1, device=q.device, dtype=torch.float32)
        nbk, nlev = 0, 0
    else:
        sk, sv, nbk, nlev = summary
    rb = max(16, triton.next_power_of_2(max(1, indices.shape[-1] // 64)))
    _attention[(triton.cdiv(t, block_m), bh)](
        q, k, v, indices, out, sk, sv,
        *q.stride(), *k.stride(), *v.stride(), *indices.stride(), *out.stride(), *sk.stride(),
        n, t, offset, nbk, nlev, d, num_heads, kv_groups,
        min(front, n), window, indices.shape[-1], route_chunk, scale, block_m, block_n, triton.next_power_of_2(d),
        summary is not None, summary_m, bool(exclude and summary is not None), rb,
        num_warps=num_warps, num_stages=num_stages)
    return out
