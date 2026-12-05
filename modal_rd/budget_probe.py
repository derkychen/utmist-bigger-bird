"""Small-scale budget R&D for Bigger Bird (see modal_rd/BUDGET_RD.md for the theory and plan).

Two modes, both on Nemotron UltraLong 8B by default (BB_MODEL=nemotron):

  stats  One dense forward per prompt with a hook in every layer. At sampled query positions it
         measures the dense attention mass a sparse pattern would drop (epsilon), split into
         sink + window (locality), router-picked keys and the oracle best keys, plus attention mass
         by distance, the dense needle mass at the last prompt token and the router rank of the
         needle. No generation; cheap.

  e2e    Same prompts, one model, a ladder of sparse configs switched in place. For each config:
         greedy answer (RULER string match), KL(dense || sparse) of the first answer token,
         top-1 agreement and prefill time.

  BB_MODEL=nemotron modal run modal_rd/app.py --module modal_rd.budget_probe \
      --args "--mode stats --task niah_multikey_1 --bytes 128000,256000,512000,1024000 --n 6 --tag s1"
  BB_MODEL=nemotron modal run modal_rd/app.py --module modal_rd.budget_probe \
      --args "--mode e2e --task niah_multikey_1 --bytes 512000 --n 12 --configs core --tag e1"
"""
import argparse
import json
import math
import re
import time
from pathlib import Path

import torch

from modal_rd import attention as rd
from modal_rd.routing_v5 import pyr_ranges, tree_route  # noqa: F401 (pyr_ranges re-exported for v5check)

RESULTS = Path("/vol/results/budget")

# Budget grid for the stats mode (all derived from one dense forward).
WINDOWS = (1024, 2048, 4096, 16384)
ROUTED = (256, 512, 1024, 2048, 4096)
PROBES = (16, 64, 256)
BLOCKS = (64, 1024)          # query-block sizes for the per-block routing estimate
DIST_EDGES = (1, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576)

# e2e ladder: keys per query ~ sink + window + routed. v3 is ~17K; Savant-class sparsity at 4M is ~3.6K.
PRESETS = {
    "core": [
        {"name": "dense", "dense": True},
        {"name": "v3_w16k_r512_q64_t256", "window": 16384, "vertical": 512, "n_route": 64, "exact_tail": 256},
        {"name": "w4k_r512_q64_t256", "window": 4096, "vertical": 512, "n_route": 64, "exact_tail": 256},
        {"name": "w2k_r1k_q64_t256", "window": 2048, "vertical": 1024, "n_route": 64, "exact_tail": 256},
        {"name": "w2k_r1k_q256_t256", "window": 2048, "vertical": 1024, "n_route": 256, "exact_tail": 256},
        {"name": "w1k_r512_q64_t256", "window": 1024, "vertical": 512, "n_route": 64, "exact_tail": 256},
        {"name": "w2k_r1k_q64_t0", "window": 2048, "vertical": 1024, "n_route": 64, "exact_tail": 0},
        {"name": "w2k_r1k_q256_t0", "window": 2048, "vertical": 1024, "n_route": 256, "exact_tail": 0},
    ],
    "smoke": [
        {"name": "dense", "dense": True},
        {"name": "w2k_r1k_q64_t256", "window": 2048, "vertical": 1024, "n_route": 64, "exact_tail": 256},
    ],
}
BASE = {"dense": False, "sink": 64, "window": 16384, "vertical": 512, "vertical_sqrt": 0.0, "n_route": 64,
        "route_pool": "mean", "route_queries": "last", "exact_tail": 256, "vertical_scope": 0,
        "route_mode": "shared", "route_block": 256, "key_block": 64, "block_score": "quest",
        "summary": "none", "summary_m": 62}
CH = {"route_mode": "chunk", "route_block": 256, "key_block": 64}
V5 = {**CH, "block_score": "mean", "summary": "pyr"}
PRESETS["v4"] = [
    {"name": "dense", "dense": True},
    {"name": "v3_w16k_r512_t256", "window": 16384, "vertical": 512, "exact_tail": 256},
    {"name": "shared_w2k_r1k_t256", "window": 2048, "vertical": 1024, "exact_tail": 256},
    {"name": "chunkq_w2k_r1k_t256", "window": 2048, "vertical": 1024, "exact_tail": 256, **CH},
    {"name": "chunkm_w2k_r1k_t256", "window": 2048, "vertical": 1024, "exact_tail": 256, **CH, "block_score": "mean"},
    {"name": "chunkq_w1k_r512_t256", "window": 1024, "vertical": 512, "exact_tail": 256, **CH},
    {"name": "chunkq_w2k_r2k_t256", "window": 2048, "vertical": 2048, "exact_tail": 256, **CH},
    {"name": "shared_w2k_r1k_t0", "window": 2048, "vertical": 1024, "exact_tail": 0},
    {"name": "chunkq_w2k_r1k_t0", "window": 2048, "vertical": 1024, "exact_tail": 0, **CH},
]


# v5: chunk routing (mean keys) + block-pyramid summaries of the far region (kernels/bigger_bird_flash_v5.py).
PRESETS["v5"] = [
    {"name": "dense", "dense": True},
    {"name": "v3_w16k_r512_t256", "window": 16384, "vertical": 512, "exact_tail": 256},
    {"name": "chunkm_w2k_r1k_t256", "window": 2048, "vertical": 1024, "exact_tail": 256, **CH, "block_score": "mean"},
    {"name": "v5_w2k_r1k_m62_t256", "window": 2048, "vertical": 1024, "exact_tail": 256, **V5},
    {"name": "v5dc_w2k_r1k_m62_t256", "window": 2048, "vertical": 1024, "exact_tail": 256, **V5, "summary": "pyr_dc"},
    {"name": "v5_w2k_r1k_m30_t256", "window": 2048, "vertical": 1024, "exact_tail": 256, **V5, "summary_m": 30},
    {"name": "v5_w1k_r1k_m62_t256", "window": 1024, "vertical": 1024, "exact_tail": 256, **V5},
    {"name": "v5_w4k_r2k_m62_t256", "window": 4096, "vertical": 2048, "exact_tail": 256, **V5},
    {"name": "v5_w2k_r1k_m62_t0", "window": 2048, "vertical": 1024, "exact_tail": 0, **V5},
]


# v5t: linear-time coarse-to-fine token router per 64-query tile, no summaries.
T2 = {"route_mode": "tile2"}
PRESETS["v5t"] = [
    {"name": "dense", "dense": True},
    {"name": "v3_w16k_r512_t256", "window": 16384, "vertical": 512, "exact_tail": 256},
    {"name": "chunkm_w2k_r1k_t256", "window": 2048, "vertical": 1024, "exact_tail": 256, **CH, "block_score": "mean"},
    {"name": "tile2_w2k_r1k_t256", "window": 2048, "vertical": 1024, "exact_tail": 256, **T2},
    {"name": "tile2_w2k_r2k_t256", "window": 2048, "vertical": 2048, "exact_tail": 256, **T2},
    {"name": "tile2_w1k_r1k_t256", "window": 1024, "vertical": 1024, "exact_tail": 256, **T2},
    {"name": "tile2_w4k_r2k_t256", "window": 4096, "vertical": 2048, "exact_tail": 256, **T2},
    {"name": "tile2_w2k_r1k_t0", "window": 2048, "vertical": 1024, "exact_tail": 0, **T2},
]


# --------------------------------------------------------------------------------------------- prompts
def needle_tokens(tokenizer, text):
    """Token indices of the needle sentence(s) for the queried key(s), from character offsets."""
    from modal_rd.model_config import tokenize_prompt
    cue = re.search(r"What (?:is the special magic (?P<one>[\w-]+)|are all values for the special magic "
                    r"(?P<multi>[\w-]+)|are the special magics for: (?P<keys>[^?]+))\?", text)
    keys = [cue["one"] or cue["multi"]] if not cue["keys"] else [k.strip() for k in cue["keys"].split(",")]
    spans = [m.span() for key in keys
             for m in re.finditer(r"The special magic " + re.escape(key) + r" is: [\w-]+\.", text)]
    enc = tokenize_prompt(tokenizer, text, return_offsets_mapping=True, truncation=False)
    offsets = enc["offset_mapping"]
    toks = sorted({i for a0, b0 in spans for i, (a, b) in enumerate(offsets) if b > a0 and a < b0 and b > a})
    return enc["input_ids"], toks


# --------------------------------------------------------------------------------------------- stats
def router_cols(attn, q, k, r):
    """[H, n] mean causal softmax prob of the last r queries, as in RDAttention.routes (route_pool=mean)."""
    n = k.shape[-2]
    r = min(r, n)
    qpos = torch.arange(n - r, n, device=q.device)
    g, hk, d = attn.groups, attn.num_kv_heads, attn.head_dim
    qa = q[0][:, qpos, :].reshape(hk, g * r, d)
    qpos_g = qpos.repeat(g)
    keypos = torch.arange(n, device=q.device)
    col = torch.empty(attn.num_heads, n, device=q.device, dtype=torch.float32)
    for k0 in range(hk):
        s = torch.matmul(qa[k0:k0 + 1], k[0, k0:k0 + 1].transpose(-1, -2)).float() * attn.scaling
        s.masked_fill_(keypos[None, None, :] > qpos_g[None, :, None], -float("inf"))
        col[k0 * g:(k0 + 1) * g] = s.softmax(-1).view(g, r, n).mean(1)
    return col


def _at(cs, idx):
    """cs[..., idx] per query row with idx < 0 -> 0. cs [g, P, n], idx [P]."""
    g = cs.shape[0]
    val = cs.gather(-1, idx.clamp(min=0)[None, :, None].expand(g, -1, 1)).squeeze(-1)
    return torch.where(idx[None, :] >= 0, val, torch.zeros_like(val))


@torch.inference_mode()
def layer_stats(attn, q, k, ctx):
    n = k.shape[-2]
    dev = q.device
    S, T, npos = ctx["sink"], ctx["tail"], ctx["n_pos"]
    g, hk = attn.groups, attn.num_kv_heads
    keypos = torch.arange(n, device=dev)
    lo = max(S + 1, n // 8)
    P = torch.linspace(lo, n - T - 1, npos, device=dev).round().long().unique()
    windows = [w for w in WINDOWS if w < n - S]
    rmax = max(ROUTED)
    needle = torch.tensor(ctx["needle"], device=dev, dtype=torch.long)

    # Router columns and rank-ordered picks per (probes, window), as in routes(): sink and the
    # final window are excluded, picks are the top-R columns.
    picks, ranks = {}, {}
    for r in PROBES:
        col = router_cols(attn, q, k, r)
        col[:, :S] = -1
        for w in windows:
            c = col.clone()
            c[:, n - w:] = -1
            picks[(r, w)] = c.topk(min(rmax, n - S - w), dim=-1).indices          # [H, <=rmax], best first
            if len(needle):
                inside = needle[(needle >= S) & (needle < n - w)]
                if len(inside):
                    best = c[:, inside].max(-1).values
                    ranks[f"{r}_{w}"] = (c > best[:, None]).sum(-1).tolist()

    out = {"n": n, "positions": P.tolist(), "eps_base": {}, "eps_route": {}, "eps_oracle": {}}
    acc = {"eps_base": {}, "eps_route": {}, "eps_oracle": {}, "eps_block": {}, "local": [], "sink": [],
           "needle_mass_last": []}
    for k0 in range(hk):
        h0, h1 = k0 * g, (k0 + 1) * g
        qs = q[0, h0:h1][:, P]                                                     # [g, P, d]
        qblocks = {}
        for B in BLOCKS:
            span = (P[:, None] - torch.arange(B, device=dev)[None, :]).clamp(min=0)  # [P, B]
            qblocks[B] = q[0, h0:h1][:, span].float().mean(2).to(q.dtype)           # [g, P, d]
        s = torch.matmul(qs, k[0, k0].transpose(-1, -2)).float() * attn.scaling    # [g, P, n]
        s.masked_fill_(keypos[None, None, :] > P[None, :, None], -float("inf"))
        A = s.softmax(-1)
        del s
        cs = A.cumsum(-1)
        sink_m = cs[..., S - 1]
        acc["sink"].append(sink_m.mean(1))
        # Non-sink mass by distance i - j in [e_a, e_b).
        ns = A.clone()
        ns[..., :S] = 0
        csn = ns.cumsum(-1)
        bins = [ns.gather(-1, P[None, :, None].expand(g, -1, 1)).squeeze(-1)]      # distance 0 (self)
        for ea, eb in zip(DIST_EDGES[:-1], DIST_EDGES[1:]):
            bins.append(_at(csn, P - ea) - _at(csn, P - eb))
        acc["local"].append(torch.stack([b.mean(1) for b in bins], -1))            # [g, bins]
        del csn
        for w in windows:
            start = (P - w).clamp(min=S)                                            # window = [start, i]
            base = sink_m + _at(cs, P) - _at(cs, start - 1)
            acc["eps_base"].setdefault(w, []).append((1 - base).mean(1))
            far = ns.masked_fill(keypos[None, None, :] >= start[None, :, None], 0)  # eligible: [S, start)
            top = far.topk(min(rmax, n), dim=-1).values.cumsum(-1)
            for R in ROUTED:
                if R <= top.shape[-1]:
                    acc["eps_oracle"].setdefault((w, R), []).append((1 - base - top[..., R - 1]).mean(1))
            for r in PROBES:
                idx = picks[(r, w)][h0:h1]                                           # [g, m]
                got = far.gather(-1, idx[:, None, :].expand(-1, len(P), -1)).cumsum(-1)
                for R in ROUTED:
                    if R <= got.shape[-1]:
                        acc["eps_route"].setdefault((r, w, R), []).append((1 - base - got[..., R - 1]).mean(1))
            # Block routing: the B queries ending at i share one pick, scored by their mean query
            # (what a per-block router could afford), evaluated on query i.
            for B, qb in qblocks.items():
                sb = torch.matmul(qb, k[0, k0].transpose(-1, -2)).float()             # [g, P, n]
                sb.masked_fill_((keypos[None, None, :] >= start[None, :, None]) | (keypos < S)[None, None, :],
                                -float("inf"))
                bidx = sb.topk(min(rmax, n), dim=-1).indices
                del sb
                got = far.gather(-1, bidx).cumsum(-1)
                for R in ROUTED:
                    if R <= got.shape[-1]:
                        acc["eps_block"].setdefault((B, w, R), []).append((1 - base - got[..., R - 1]).mean(1))
            del far, top
        del A, cs, ns
        if len(needle):
            s_last = torch.matmul(q[0, h0:h1, n - 1:n], k[0, k0].transpose(-1, -2)).float() * attn.scaling
            acc["needle_mass_last"].append(s_last.softmax(-1)[:, 0, needle].sum(-1))
    rnd = lambda t: [round(x, 5) for x in torch.cat(t).tolist()]
    out["eps_base"] = {str(w): rnd(v) for w, v in acc["eps_base"].items()}
    out["eps_oracle"] = {f"{w}_{R}": rnd(v) for (w, R), v in acc["eps_oracle"].items()}
    out["eps_route"] = {f"{r}_{w}_{R}": rnd(v) for (r, w, R), v in acc["eps_route"].items()}
    out["eps_block"] = {f"{B}_{w}_{R}": rnd(v) for (B, w, R), v in acc["eps_block"].items()}
    out["sink"] = rnd(acc["sink"])
    out["local"] = [[round(x, 5) for x in row] for row in torch.cat(acc["local"]).tolist()]
    out["needle_mass_last"] = rnd(acc["needle_mass_last"]) if acc["needle_mass_last"] else []
    out["needle_rank"] = ranks
    return out


# Output-error designs: (name, window, routing, routed R, summary).
# routing: none | shared (v3 router) | block (per-query, mean of the previous 64 queries, token top-R) | oracle |
#          chunk (v4/v5 kernel router: 256-query chunk mean query vs mean keys of 64-key blocks, top R/64 blocks).
# summary: None; ("block", b) = mean-pooled K/V blocks of b tokens; ("slots", M) = M equal blocks spanning the
#          prompt; ("pyr", m) / ("pyr_dc", m) = block pyramid (v5 kernel): going back from the window edge, at most
#          m + 1 aligned blocks of 64 tokens, then of 128, 256, ... (O(m log n) slots). "_dc" = routed tokens stay
#          inside their summary (as the kernel does); otherwise each summary excludes the tokens kept exactly.
DESIGN_SETS = {
    "a": (
        ("v3_w16k_shared512", 16384, "shared", 512, None),
        ("w2k", 2048, "none", 0, None),
        ("w2k_shared1k", 2048, "shared", 1024, None),
        ("w2k_block1k", 2048, "block", 1024, None),
        ("w2k_oracle1k", 2048, "oracle", 1024, None),
        ("w2k_sum64", 2048, "none", 0, ("block", 64)),
        ("w2k_block1k_sum64", 2048, "block", 1024, ("block", 64)),
        ("w2k_block1k_slots512", 2048, "block", 1024, ("slots", 512)),
        ("w2k_oracle1k_sum64", 2048, "oracle", 1024, ("block", 64)),
    ),
    "v5": (
        ("v3_w16k_shared512", 16384, "shared", 512, None),
        ("w2k_chunk1k", 2048, "chunk", 1024, None),
        ("w2k_chunk1k_slots512", 2048, "chunk", 1024, ("slots", 512)),
        ("w2k_pyr62_dc", 2048, "none", 0, ("pyr_dc", 62)),
        ("w2k_chunk1k_pyr30_dc", 2048, "chunk", 1024, ("pyr_dc", 30)),
        ("w2k_chunk1k_pyr62_dc", 2048, "chunk", 1024, ("pyr_dc", 62)),
        ("w2k_chunk1k_pyr62", 2048, "chunk", 1024, ("pyr", 62)),
        ("w1k_chunk1k_pyr62_dc", 1024, "chunk", 1024, ("pyr_dc", 62)),
        ("w4k_chunk2k_pyr62_dc", 4096, "chunk", 2048, ("pyr_dc", 62)),
        ("w2k_oracle1k_pyr62_dc", 2048, "oracle", 1024, ("pyr_dc", 62)),
    ),
    # Routers that work per 64-query kernel tile, all with pyramid summaries (see tile_route).
    "v5r": (
        ("v3_w16k_shared512", 16384, "shared", 512, None),
        ("w2k_chunk1k_pyr62_dc", 2048, "chunk", 1024, ("pyr_dc", 62)),
        ("w2k_tmean1k_pyr62_dc", 2048, "tmean", 1024, ("pyr_dc", 62)),
        ("w2k_tmass1k_pyr62_dc", 2048, "tmass", 1024, ("pyr_dc", 62)),
        ("w2k_ttree1k_pyr62_dc", 2048, "ttree", 1024, ("pyr_dc", 62)),
        ("w2k_toracle1k_pyr62_dc", 2048, "toracle", 1024, ("pyr_dc", 62)),
        ("w2k_oracle1k_pyr62_dc", 2048, "oracle", 1024, ("pyr_dc", 62)),
        ("w2k_tmass2k_pyr62_dc", 2048, "tmass", 2048, ("pyr_dc", 62)),
        ("w4k_ttree2k_pyr62_dc", 4096, "ttree", 2048, ("pyr_dc", 62)),
    ),
    # Token-granular per-tile routers, no summaries (summaries hurt end to end, see BUDGET_RD.md).
    "v5t": (
        ("v3_w16k_shared512", 16384, "shared", 512, None),
        ("w2k_shared1k", 2048, "shared", 1024, None),
        ("w2k_chunk1k", 2048, "chunk", 1024, None),
        ("w2k_ttree1k", 2048, "ttree", 1024, None),
        ("w2k_t2stage1k", 2048, "t2stage", 1024, None),
        ("w2k_ttokoracle1k", 2048, "ttokoracle", 1024, None),
        ("w2k_oracle1k", 2048, "oracle", 1024, None),
        ("w2k_t2stage2k", 2048, "t2stage", 2048, None),
        ("w4k_t2stage2k", 4096, "t2stage", 2048, None),
    ),
}
DESIGNS = DESIGN_SETS["a"]
KB = 64         # base summary / routing key block


def tile_route(kind, attn, q, kk, h0, h1, P, eb, R, kbsum, S, n, m=62):
    """Block routers for the 64-query tile containing each sampled query P. Returns base-block ids [g, P, R/64]."""
    dev, B, nbk = q.device, R // KB, kbsum.shape[0]
    g = h1 - h0
    tiles = (torch.div(P, 64, rounding_mode="floor")[:, None] * 64 + torch.arange(64, device=dev)).clamp(max=n - 1)
    qt = q[0, h0:h1][:, tiles].float()                                               # [g, P, 64, d]
    far = torch.arange(nbk, device=dev)[None, :] < eb[:, None]                       # [P, nbk]
    kbar = kbsum / KB
    if kind == "ttree":
        PK = torch.nn.functional.pad(kbsum.double().cumsum(0), (0, 0, 1, 0))
        return tree_route(qt, PK, eb, m, B, attn.scaling)
    if kind == "t2stage":
        # Coarse-to-fine: the linear tree router proposes 4B blocks, then the tile keeps the R tokens inside them
        # with the largest estimated attention mass sum_i exp(q_i . k_j * scale - M_i).
        PK = torch.nn.functional.pad(kbsum.double().cumsum(0), (0, 0, 1, 0))
        blk = tree_route(qt, PK, eb, m, 4 * B, attn.scaling)                          # [g, P, 4B]
        cand = (S + blk.clamp(min=0)[..., None] * KB + torch.arange(KB, device=dev)).flatten(-2)   # [g, P, 4R]
        dead = (blk < 0)[..., None].expand(-1, -1, -1, KB).flatten(-2)
        lg = torch.einsum("gpqd,gpcd->gpqc", qt, kk[cand].float()) * attn.scaling
        lg.masked_fill_(dead[:, :, None, :], -float("inf"))
        M = lg.amax(-1, keepdim=True).clamp(min=-1e30)
        sc = torch.exp(lg - M).sum(2).masked_fill(dead, -float("inf"))
        top = sc.topk(min(R, sc.shape[-1]), -1)
        return ("tokens", torch.where(top.values.isfinite(), cand.gather(-1, top.indices), -1))
    if kind == "ttokoracle":
        # Exact per-tile token oracle: R far tokens with the largest dense attention mass summed over the tile.
        keypos = torch.arange(n, device=dev)
        out = torch.full((g, len(P), R), -1, dtype=torch.long, device=dev)
        for pi in range(len(P)):
            st = torch.matmul(qt[:, pi].to(kk.dtype), kk.T).float() * attn.scaling     # [g, 64, n]
            st.masked_fill_(keypos[None, None, :] > tiles[pi][None, :, None], -float("inf"))
            mass = st.softmax(-1).sum(1)
            far_t = (keypos >= S) & (keypos < S + eb[pi] * KB)
            mass = mass.masked_fill(~far_t[None], -float("inf"))
            top = mass.topk(min(R, n), -1)
            out[:, pi] = torch.where(top.values.isfinite(), top.indices, -1)
            del st
        return ("tokens", out)
    if kind == "tmean":
        sc = qt.mean(2) @ kbar.T
    elif kind == "tmass":
        lg = (qt @ kbar.T) * attn.scaling                                            # [g, P, 64, nbk]
        lg.masked_fill_(~far[None, :, None, :], -float("inf"))
        sc = lg.softmax(-1).nan_to_num(0.0).sum(2)
    elif kind == "toracle":
        keypos = torch.arange(n, device=dev)
        sc = torch.zeros(g, len(P), nbk, device=dev)
        for pi in range(len(P)):
            st = torch.matmul(qt[:, pi].to(kk.dtype), kk.T).float() * attn.scaling     # [g, 64, n]
            st.masked_fill_(keypos[None, None, :] > tiles[pi][None, :, None], -float("inf"))
            sc[:, pi] = st.softmax(-1)[..., S:S + nbk * KB].view(g, 64, nbk, KB).sum((1, 3))
            del st
    else:
        raise ValueError(kind)
    sc = sc.masked_fill(~far[None], -float("inf"))
    top = sc.topk(min(B, nbk), -1)
    return torch.where(top.values.isfinite(), top.indices, -1)


@torch.inference_mode()
def layer_outerr(attn, q, k, v, ctx):
    """Relative output error ||o~ - o|| / ||o|| at sampled query positions for each design in ctx["designs"].

    Summary branch (approximate, untrained): far keys in [S, start) are grouped into blocks; each block
    enters the joint softmax with logit q . mean(k_block) * scale + ln(|block|) and value mean(v_block).
    Tokens between the last full block and the window are kept exact."""
    designs = ctx.get("designs", DESIGNS)
    n = k.shape[-2]
    dev = q.device
    S, T, npos = ctx["sink"], ctx["tail"], ctx["n_pos"]
    g, hk, d = attn.groups, attn.num_kv_heads, attn.head_dim
    keypos = torch.arange(n, device=dev)
    P = torch.linspace(max(S + 1, n // 8), n - T - 1, npos, device=dev).round().long().unique()
    shared = {}
    for w in {d_[1] for d_ in designs if d_[2] == "shared"}:
        col = router_cols(attn, q, k, 64)
        col[:, :S] = -1
        col[:, n - w:] = -1
        shared[w] = col
    nbk = (n - S) // KB
    acc = {}
    for k0 in range(hk):
        h0, h1 = k0 * g, (k0 + 1) * g
        qs = q[0, h0:h1][:, P]
        kk, vv = k[0, k0], v[0, k0].float()
        s = torch.matmul(qs, kk.transpose(-1, -2)).float() * attn.scaling
        s.masked_fill_(keypos[None, None, :] > P[None, :, None], -float("inf"))
        o = torch.matmul(s.softmax(-1), vv)                                         # [g, P, d]
        onorm = o.norm(dim=-1)
        span = (P[:, None] - torch.arange(64, device=dev)[None, :]).clamp(min=0)
        qb = q[0, h0:h1][:, span].float().mean(2).to(q.dtype)
        kbsum = kk[S:S + nbk * KB].float().view(nbk, KB, d).sum(1)                  # [nbk, d]
        vbsum = vv[S:S + nbk * KB].view(nbk, KB, d).sum(1)
        c0 = torch.div(P, 256, rounding_mode="floor") * 256
        qcm = torch.stack([q[0, h0:h1, c:min(c + 256, n)].float().mean(1) for c in c0.tolist()], 1)   # [g, P, d]
        for name, w, routing, R, summ in designs:
            if w >= n - S:
                continue
            start = (P - w).clamp(min=S)
            kept = (keypos[None, :] < S) | ((keypos[None, :] >= start[:, None]) & (keypos[None, :] <= P[:, None]))
            kept = kept[None].expand(g, -1, -1).clone()                              # [g, P, n]
            far_ok = (keypos[None, :] >= S) & (keypos[None, :] < start[:, None])     # [P, n]
            ridx = None
            if routing == "shared":
                idx = shared[w][h0:h1].topk(min(R, n - S - w), dim=-1).indices        # [g, R]
                ridx = idx[:, None, :].expand(-1, len(P), -1)
            elif routing in ("block", "oracle"):
                sc = torch.matmul(qb, kk.transpose(-1, -2)).float() if routing == "block" else s.clone()
                sc.masked_fill_(~far_ok[None], -float("inf"))
                ridx = sc.topk(R, dim=-1).indices
                del sc
            elif routing == "chunk":
                sc = qcm @ (kbsum / KB).T                                             # [g, P, nbk]
                bend = S + (torch.arange(nbk, device=dev) + 1) * KB
                sc.masked_fill_(~(bend[None, :] <= (c0 - w + 1)[:, None])[None], -float("inf"))
                top = sc.topk(min(R // KB, nbk), dim=-1)
                ridx = (S + top.indices[..., None] * KB + torch.arange(KB, device=dev)).flatten(-2)
                dead = ~top.values.isfinite()[..., None].expand(-1, -1, -1, KB).flatten(-2)
                ridx = ridx.masked_fill(dead, 0)                                     # sink: never far
                del sc
            elif routing in ("tmean", "tmass", "ttree", "toracle", "t2stage", "ttokoracle"):
                eb = torch.div(start - S, KB, rounding_mode="floor").clamp(min=0)
                blk = tile_route(routing, attn, q, kk, h0, h1, P, eb, R, kbsum, S, n)
                if isinstance(blk, tuple):                                             # token-level routers
                    ridx = blk[1].clamp(min=0)
                else:
                    ridx = (S + blk.clamp(min=0)[..., None] * KB + torch.arange(KB, device=dev)).flatten(-2)
                    ridx = ridx.masked_fill((blk < 0)[..., None].expand(-1, -1, -1, KB).flatten(-2), 0)
            rlive = None
            if ridx is not None:
                rlive = far_ok[None].expand(g, -1, -1).gather(-1, ridx)
                kept |= torch.zeros_like(kept).scatter_(-1, ridx, rlive)
            kept &= (keypos[None, None, :] <= P[None, :, None])
            logits = s.masked_fill(~kept, -float("inf"))
            if summ is None:
                ot = torch.matmul(logits.softmax(-1), vv)
            elif summ[0] in ("pyr", "pyr_dc"):
                e0 = torch.div(start - S, KB, rounding_mode="floor").clamp(min=0)
                rem = (keypos[None, :] >= (S + e0 * KB)[:, None]) & (keypos[None, :] < start[:, None])
                logits = torch.where(rem[None], s, logits)
                bs, be, bok = pyr_ranges(e0, summ[1])                                 # [P, J]
                PK = torch.nn.functional.pad(kbsum.double().cumsum(0), (0, 0, 1, 0))
                PV = torch.nn.functional.pad(vbsum.double().cumsum(0), (0, 0, 1, 0))
                ksum = (PK[be] - PK[bs]).float()[None].expand(g, -1, -1, -1)          # [g, P, J, d]
                vsum = (PV[be] - PV[bs]).float()[None].expand(g, -1, -1, -1)
                cnt = ((be - bs) * KB).float()[None].expand(g, -1, -1)
                if summ[0] == "pyr" and ridx is not None:
                    blk = torch.div(ridx - S, KB, rounding_mode="floor")              # [g, P, R]
                    live = rlive & (ridx < (S + e0 * KB)[None, :, None])
                    match = ((blk[..., None] >= bs[None, :, None]) & (blk[..., None] < be[None, :, None])
                             & bok[None, :, None] & live[..., None]).float()           # [g, P, R, J]
                    ksum = ksum - torch.einsum("gprj,gprd->gpjd", match, kk[ridx].float())
                    vsum = vsum - torch.einsum("gprj,gprd->gpjd", match, vv[ridx])
                    cnt = cnt - match.sum(2)
                    del match
                c = cnt.clamp(min=1)
                kmean, vmean = ksum / c[..., None], vsum / c[..., None]
                sl = torch.einsum("gpd,gpjd->gpj", qs.float(), kmean) * attn.scaling + c.log()
                sl.masked_fill_(~bok[None] | (cnt < 0.5), -float("inf"))
                z = torch.cat([logits, sl], -1).softmax(-1)
                ot = torch.matmul(z[..., :n], vv) + torch.einsum("gpj,gpjd->gpd", z[..., n:], vmean)
                del kmean, vmean, ksum, vsum
            else:
                b = summ[1] if summ[0] == "block" else max(64, -(-(n - S) // summ[1]))
                nb = (n - S) // b
                kblk = kk[S:S + nb * b].float().view(nb, b, d)
                vblk = vv[S:S + nb * b].view(nb, b, d)
                bend = S + (torch.arange(nb, device=dev) + 1) * b                     # block end (exclusive)
                ok = bend[None, :] <= start[:, None]                                  # [P, nb] fully far blocks
                # exact remainder: far tokens after the last full block
                last_end = S + (((start - S) // b) * b)
                rem = (keypos[None, :] >= last_end[:, None]) & (keypos[None, :] < start[:, None])
                logits = torch.where(rem[None], s, logits)
                # Each block summarises only its tokens that are not already kept exactly (routed ones).
                ex = kept[..., S:S + nb * b].reshape(g, len(P), nb, b).float()
                cnt = b - ex.sum(-1)                                                   # [g, P, nb]
                kmean = (kblk.sum(1)[None, None] - torch.einsum("gpnb,nbd->gpnd", ex, kblk)) / cnt.clamp(min=1)[..., None]
                vmean = (vblk.sum(1)[None, None] - torch.einsum("gpnb,nbd->gpnd", ex, vblk)) / cnt.clamp(min=1)[..., None]
                sl = torch.einsum("gpd,gpnd->gpn", qs.float(), kmean) * attn.scaling + cnt.clamp(min=1).log()
                sl.masked_fill_(~ok[None] | (cnt == 0), -float("inf"))
                z = torch.cat([logits, sl], -1).softmax(-1)
                ot = torch.matmul(z[..., :n], vv) + torch.einsum("gpn,gpnd->gpd", z[..., n:], vmean)
                del ex, kmean, vmean
            err = (ot - o).norm(dim=-1) / onorm.clamp(min=1e-6)
            acc.setdefault(name, []).append(err.mean(1))
            del logits, kept
        del s
    return {"n": n, "relerr": {name: [round(x, 5) for x in torch.cat(v_).tolist()] for name, v_ in acc.items()}}


def install_stats_hook(ctx):
    orig = rd.RDAttention.exact_attention

    def patched(self, q, k, v, t, n):
        if ctx.get("on") and t == n and t > 1:
            if ctx.get("outerr"):
                ctx["layers"].append(layer_outerr(self, q, k, v, ctx))
            else:
                ctx["layers"].append(layer_stats(self, q, k, ctx))
        return orig(self, q, k, v, t, n)
    rd.RDAttention.exact_attention = patched


# --------------------------------------------------------------------------------------------- e2e
def set_config(model, cfg):
    full = {**BASE, **{k: v for k, v in cfg.items() if k != "name"}}
    for layer in model.model.layers:
        for key, val in full.items():
            setattr(layer.self_attn, key, val)


def score(gen, answers):
    flat = re.sub(r"\s", "", gen)
    hits = [a in flat for a in answers]
    return all(hits), sum(hits) / len(hits)


def run_config(model, tokenizer, ids, max_new):
    events = []

    def pre(m, a, kw):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        events.append([e, None])

    def post(m, a, kw, o):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        events[-1][1] = e
    hp = model.register_forward_pre_hook(pre, with_kwargs=True)
    hq = model.register_forward_hook(post, with_kwargs=True)
    try:
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new,
                                 do_sample=False, use_cache=True, output_logits=True,
                                 return_dict_in_generate=True, pad_token_id=tokenizer.pad_token_id)
        torch.cuda.synchronize()
    finally:
        hp.remove()
        hq.remove()
    gen = tokenizer.decode(out.sequences[0, ids.shape[1]:], skip_special_tokens=True)
    logp = out.logits[0][0].float().log_softmax(-1)
    prefill = events[0][0].elapsed_time(events[0][1]) / 1000
    decode = [a.elapsed_time(b) for a, b in events[1:]]
    return {"generated": gen, "logp": logp, "prefill_s": prefill,
            "decode_ms_per_token": sum(decode) / len(decode) if decode else None,
            "peak_gb": torch.cuda.max_memory_allocated() / 1e9}


# --------------------------------------------------------------------------------------------- main
def main():
    from transformers import AutoModelForCausalLM

    from modal_rd.cpu_embed import install_cpu_embedding
    from modal_rd.mlp_chunk import install_chunked_mlp
    from modal_rd.model_config import model_metadata
    from modal_rd.niah import MODEL_PATH, load_tokenizer, prepare_task

    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["stats", "outerr", "e2e"], required=True)
    p.add_argument("--task", default="niah_multikey_1")
    p.add_argument("--bytes", default="512000")
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--depth", type=float, default=0.5)
    p.add_argument("--n-pos", type=int, default=64, help="stats: sampled query positions per layer")
    p.add_argument("--configs", default="core", help="e2e: preset name or JSON list of configs")
    p.add_argument("--max-new", type=int, default=48)
    p.add_argument("--mlp-chunk", type=int, default=8192)
    p.add_argument("--designs", default="a", choices=sorted(DESIGN_SETS), help="outerr: design set")
    p.add_argument("--tag", required=True)
    a = p.parse_args()

    tokenizer = load_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 low_cpu_mem_usage=True).cuda().eval()
    rd.install(model, "vs" if a.mode == "e2e" else "dense_rd", **{k: v for k, v in BASE.items() if k != "dense"})
    if a.mlp_chunk:
        install_chunked_mlp(model, a.mlp_chunk)
    install_cpu_embedding(model)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS / f"{a.tag}.json"
    configs = PRESETS[a.configs] if a.configs in PRESETS else json.loads(a.configs)
    report = {**model_metadata(), "mode": a.mode, "task": a.task, "depth": a.depth, "n_pos": a.n_pos,
              "windows": WINDOWS, "routed": ROUTED, "probes": PROBES, "blocks": BLOCKS, "dist_edges": DIST_EDGES,
              "configs": configs if a.mode == "e2e" else None, "designs": DESIGN_SETS[a.designs] if a.mode == "outerr" else None, "gpu": torch.cuda.get_device_name(0),
              "torch": torch.__version__, "rows": []}
    ctx = {"on": False, "layers": [], "sink": BASE["sink"], "tail": BASE["exact_tail"], "n_pos": a.n_pos,
           "outerr": a.mode == "outerr", "designs": DESIGN_SETS[a.designs]}
    if a.mode in ("stats", "outerr"):
        install_stats_hook(ctx)
    for nbytes in map(int, a.bytes.split(",")):
        rows, skipped = prepare_task(tokenizer, a.task, nbytes, a.n, depth=a.depth, start=a.start)
        for row in rows:
            ids_list, needle = needle_tokens(tokenizer, row["text"])
            ids = torch.tensor([ids_list], device="cuda")
            rec = {"bytes": nbytes, "idx": row["idx"], "tokens": len(ids_list), "answers": row["answers"],
                   "needle_tokens": needle, "skipped_ambiguous": skipped}
            t0 = time.time()
            if a.mode in ("stats", "outerr"):
                ctx.update(on=True, layers=[], needle=needle)
                with torch.inference_mode():
                    model(input_ids=ids, use_cache=False, logits_to_keep=1)
                ctx["on"] = False
                rec["layers"] = ctx["layers"]
                print(f"STATS bytes={nbytes} idx={row['idx']} tok={len(ids_list)} needle={len(needle)} "
                      f"wall={time.time() - t0:.1f}s", flush=True)
            else:
                rec["results"] = {}
                dense_logp = None
                for cfg in configs:
                    set_config(model, cfg)
                    r = run_config(model, tokenizer, ids, a.max_new)
                    exact, partial = score(r["generated"], row["answers"])
                    logp = r.pop("logp")
                    if cfg.get("dense"):
                        dense_logp = logp
                    if dense_logp is not None:
                        pd = dense_logp.exp()
                        r["kl_first"] = float((pd * (dense_logp - logp)).sum())
                        r["top1_agree"] = bool(dense_logp.argmax() == logp.argmax())
                        r["logp_dense_top1"] = float(logp[dense_logp.argmax()])
                    rec["results"][cfg["name"]] = {"exact": exact, "partial": partial, **r}
                    print(f"E2E bytes={nbytes} idx={row['idx']} tok={len(ids_list)} cfg={cfg['name']} exact={exact} "
                          f"kl={r.get('kl_first', 0):.4f} prefill={r['prefill_s']:.2f}s gen={r['generated'][:40]!r}",
                          flush=True)
            report["rows"].append(rec)
            out_path.write_text(json.dumps(report))
    print("DONE", out_path, flush=True)


if __name__ == "__main__":
    main()
