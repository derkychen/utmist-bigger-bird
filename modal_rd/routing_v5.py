"""Linear-time routers for Bigger Bird R&D (modal_rd/BUDGET_RD.md, v5).

Block pyramid: base blocks of 64 keys after the sink; level l groups 2^l base blocks (aligned). For a far region
of e0 base blocks, `pyr_ranges` covers it going back from its end with at most m + 1 blocks per level, so a tile
sees O(m log n) ranges whose size is about 1/m of their distance.

`tree_route`: best-first descent of that pyramid scoring each range by the tile's estimated attention mass.
`tile2_routes`: coarse-to-fine token router per 64-query tile (tree -> candidate blocks -> top tokens).
"""
import torch
import torch.nn.functional as F

KB = 64


def pyr_ranges(e0, m):
    """Block-pyramid ranges in base-block units for far regions [0, e0) (one per row) -> s, e, ok [P, J].

    Level l uses aligned blocks of 2^l base blocks; going back from E_l it takes at most m + 1 of them, stopping at
    E_{l+1} = floor((E_l - m 2^l) / 2^{l+1}) 2^{l+1} (aligned for the next level)."""
    E, out, lvl = e0.clone(), [], 0
    ar = torch.arange(m + 1, device=e0.device)
    while True:
        size = 1 << lvl
        t = E - m * size
        En = torch.where(t > 0, torch.div(t, 2 * size, rounding_mode="floor") * 2 * size, torch.zeros_like(t))
        e = E[:, None] - ar[None] * size
        s = e - size
        ok = s >= En[:, None]
        out.append((s.clamp(min=0), e.clamp(min=0), ok))
        E, lvl = En, lvl + 1
        if not bool((E > 0).any()):
            break
    return (torch.cat([o[0] for o in out], 1), torch.cat([o[1] for o in out], 1), torch.cat([o[2] for o in out], 1))


def tree_route(qt, PK, eb, m, B, scale, beam=None):
    """Best-first descent of the block pyramid for query tiles.

    qt [g, P, Q, d] tile queries (fp32); PK [nbk + 1, d] fp64 prefix sums of base-block key sums; eb [P] far blocks.
    Start from the pyramid ranges covering [0, eb) (O(m log n)); score each range by the tile's estimated attention
    mass sum_i exp(q_i . mean(K_range) * scale + ln|range| - M_i), with M_i fixed per query by the initial cover;
    keep the top `beam`, split each kept range into its two aligned halves, rescore, repeat until only base blocks
    remain; return the top B base blocks [g, P, B] (-1 = none). Cost per tile O((m + beam) log n * Q * d)."""
    beam = beam or 2 * B
    g = qt.shape[0]
    a, e, ok = (x[None].expand(g, -1, -1) for x in pyr_ranges(eb, m))

    def score(a, e, ok, M=None):
        cnt = (e - a).clamp(min=1)
        kbar = ((PK[e] - PK[a]) / (cnt[..., None] * KB)).float()
        sc = torch.einsum("gpqd,gpnd->gpqn", qt, kbar) * scale + (cnt.float() * KB).log()[:, :, None, :]
        sc = sc.masked_fill(~ok[:, :, None, :], -float("inf"))
        if M is None:
            M = sc.amax(-1, keepdim=True).clamp(min=-1e30)
        return torch.exp(sc - M).sum(2), M

    sc, M = score(a, e, ok)
    while True:
        top = sc.topk(min(beam, sc.shape[-1]), -1)
        a, e = a.gather(-1, top.indices), e.gather(-1, top.indices)
        ok = ok.gather(-1, top.indices) & (top.values > 0)
        sc = top.values
        split = ((e - a) > 1) & ok
        if not bool(split.any()):
            break
        mid = a + (e - a) // 2
        a, e, ok = (torch.cat([a, torch.where(split, mid, a)], -1), torch.cat([torch.where(split, mid, e), e], -1),
                    torch.cat([ok, split], -1))
        sc, _ = score(a, e, ok, M)
    top = sc.topk(min(B, sc.shape[-1]), -1)
    blk = a.gather(-1, top.indices)
    live = ok.gather(-1, top.indices) & (top.values > 0) & ((e - a).gather(-1, top.indices) == 1)
    return torch.where(live, blk, -1)


@torch.inference_mode()
def tile2_routes(q, k, *, sink, window, vertical, groups, scale, m=62, cand_mult=4, step_bytes=256 * 2 ** 20):
    """Token routes per 64-query tile, shared by the query heads of each KV head: [H, ceil(n / 64), vertical].

    Per tile: e0 = floor((first query - window + 1 - sink) / 64) far base blocks (all routed tokens then lie before
    every query's window); the tree router proposes cand_mult * vertical / 64 blocks using all g * 64 queries of the
    tile, then the `vertical` candidate tokens with the largest estimated mass sum_i exp(q_i . k_j * scale - M_i)
    are kept. Cost O(n log n * d) for fixed budgets; no n x n score matrix."""
    H, n, d = q.shape[1], k.shape[-2], k.shape[-1]
    hk = H // groups
    S, W, R = sink, window, vertical
    nt = -(-n // KB)
    out = torch.full((H, nt, R), -1, dtype=torch.int32, device=q.device)
    nbk = (n - S) // KB
    if nbk <= 0 or R <= 0:
        return out
    first = torch.arange(nt, device=q.device) * KB
    eb = torch.div((first - W + 1 - S).clamp(min=0), KB, rounding_mode="floor")
    live_tiles = torch.nonzero(eb > 0).flatten()
    if live_tiles.numel() == 0:
        return out
    t_lo = int(live_tiles[0])
    B = max(1, cand_mult * R // KB)
    # Tiles per step so the fp32 [tiles, g*64, B*64] candidate-score buffer stays near step_bytes.
    tiles_per_step = max(8, int(step_bytes // (4 * groups * KB * B * KB)))
    qpad = F.pad(q[0], (0, 0, 0, nt * KB - n))                                       # [H, nt*64, d]
    for h in range(hk):
        kh = k[0, h]
        kbsum = kh[S:S + nbk * KB].reshape(nbk, KB, d).sum(1, dtype=torch.float32)
        PK = F.pad(kbsum.double().cumsum(0), (0, 0, 1, 0))
        for t0 in range(t_lo, nt, tiles_per_step):
            t1 = min(nt, t0 + tiles_per_step)
            qt = qpad[h * groups:(h + 1) * groups, t0 * KB:t1 * KB].float()
            qt = qt.reshape(groups, t1 - t0, KB, d).transpose(0, 1).reshape(1, t1 - t0, groups * KB, d)
            blk = tree_route(qt, PK, eb[t0:t1], m, B, scale)[0]                       # [Tc, B]
            cand = (S + blk.clamp(min=0)[..., None] * KB + torch.arange(KB, device=q.device)).flatten(-2)
            dead = (blk < 0)[..., None].expand(-1, -1, KB).flatten(-2)                 # [Tc, B*64]
            lg = torch.einsum("tqd,tcd->tqc", qt[0].to(kh.dtype), kh[cand]).float() * scale
            lg.masked_fill_(dead[:, None, :], -float("inf"))
            M = lg.amax(-1, keepdim=True).clamp(min=-1e30)
            sc = torch.exp(lg - M).sum(1).masked_fill(dead, -float("inf"))
            del lg
            top = sc.topk(min(R, sc.shape[-1]), -1)
            tok = torch.where(top.values.isfinite(), cand.gather(-1, top.indices), -1).sort(-1).values
            out[h * groups:(h + 1) * groups, t0:t1, :tok.shape[-1]] = tok.to(torch.int32)[None]
    return out
