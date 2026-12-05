"""Correctness and speed of kernels/bigger_bird_flash_v6.py against kernels/bigger_bird_flash.py.

  BB_GPU=B200 modal run modal_rd/app.py --module modal_rd.kernel_v6_check --args "--tag k6_b200"
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from kernels.bigger_bird_flash import bigger_bird_flash
from kernels.bigger_bird_flash_v6 import bigger_bird_flash_v6

RESULTS = Path("/vol/results/budget")
H, HK, D = 32, 8, 128


def qkv(n, t=None, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    t = t or n
    q = torch.randn(t, H, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
    k = torch.randn(n, HK, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
    v = torch.randn(n, HK, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
    return q, k, v


def shared_routes(n, front, window, r, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    far = max(n - window - front, 1)
    r = min(r, far)
    idx = torch.stack([torch.randperm(far, device="cuda", generator=g)[:r] + front for _ in range(H)]).sort(-1).values
    return idx.to(torch.int32)[:, None, :]


def tile_routes(n, front, window, r, chunk=64, seed=0):
    """Per-query-tile routes (v5t style): tile i routes among keys before its window, -1 padded."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    nt = -(-n // chunk)
    idx = torch.full((H, nt, r), -1, dtype=torch.int32, device="cuda")
    for i in range(nt):
        far = i * chunk - window + 1 - front
        if far <= 0:
            continue
        m = min(r, far)
        idx[:, i, :m] = (torch.randint(0, far, (H, m), device="cuda", generator=g) + front).sort(-1).values.to(torch.int32)
    return idx


def compare(name, q, k, v, idx, **kw):
    a = bigger_bird_flash(q, k, v, idx, token_mask=None, num_heads=H, kv_groups=H // HK, scale=D ** -0.5, **kw)
    out = {"case": name, "max_abs": 0.0, "max_rel_row": 0.0}
    for cfg in ((64, 64, 4, 2, 0, 0), (128, 64, 8, 2, 0, 0), (64, 128, 4, 2, 0, 0), (128, 128, 8, 2, 0, 0),
                (128, 64, 4, 2, 1, 0), (128, 128, 8, 2, 1, 0), (128, 64, 4, 2, 1, 1)):
        if kw.get("route_chunk") and kw["route_chunk"] % cfg[0]:
            continue                                  # per-tile routes need route_chunk % block_m == 0
        try:
            b = bigger_bird_flash_v6(q, k, v, idx, num_heads=H, kv_groups=H // HK, scale=D ** -0.5, block_m=cfg[0],
                                     block_n=cfg[1], num_warps=cfg[2], num_stages=cfg[3], tma=bool(cfg[4]),
                                     ws=bool(cfg[5]), **kw)
        except Exception as exc:
            out.setdefault("errors", []).append([list(cfg), str(exc).splitlines()[0][:160]])
            continue
        for h in range(H):
            diff = (a[h].float() - b[h].float())
            out["max_abs"] = max(out["max_abs"], float(diff.abs().max()))
            rel = diff.norm(dim=-1) / a[h].float().norm(dim=-1).clamp(min=1e-6)
            out["max_rel_row"] = max(out["max_rel_row"], float(rel.max()))
    print("CHECK", json.dumps(out), flush=True)
    return out


def bench(fn, reps=3):
    fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1048576)
    p.add_argument("--tag", required=True)
    a = p.parse_args()
    rep = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "checks": [], "speed": []}
    S, W, R = 64, 16384, 512
    n = 70001
    q, k, v = qkv(n)
    rep["checks"].append(compare("v3 n=70001", q, k, v, shared_routes(n, S, W, R), front=S, window=W, route_chunk=None))
    rep["checks"].append(compare("exact tail 256 of 70001", q[:, -256:], k, v,
                                 torch.full((H, 1, 1), -1, dtype=torch.int32, device="cuda"), front=0, window=n,
                                 route_chunk=None))
    rep["checks"].append(compare("window > n", q[:, :5000], k[:, :5000], v[:, :5000],
                                 torch.full((H, 1, 1), -1, dtype=torch.int32, device="cuda"), front=S, window=W,
                                 route_chunk=None))
    n2 = 40000
    q2, k2, v2 = qkv(n2, seed=1)
    rep["checks"].append(compare("tile routes W2K R2K", q2, k2, v2, tile_routes(n2, S, 2048, 2048), front=S,
                                 window=2048, route_chunk=64))
    rep["checks"].append(compare("W=100 (not a tile multiple)", q2, k2, v2, shared_routes(n2, S, 100, 300),
                                 front=S, window=100, route_chunk=None))
    del q, k, v, q2, k2, v2
    torch.cuda.empty_cache()

    n = a.n
    q, k, v = qkv(n)
    idx = shared_routes(n, S, W, R)
    flops = 4 * (n * (S + W + R) - W * W // 2) * D * H
    kw = dict(front=S, window=W, route_chunk=None, num_heads=H, kv_groups=H // HK, scale=D ** -0.5)
    t = bench(lambda: bigger_bird_flash(q, k, v, idx, token_mask=None, **kw))
    rep["speed"].append({"kernel": "v3", "cfg": [64, 64, 4, 2], "s": t, "tflops": flops / t / 1e12})
    print("SPEED", json.dumps(rep["speed"][-1]), flush=True)
    cfgs = [(bm, bn, nw, ns, 0, 0) for bm, bn, nw, ns in (
        (64, 64, 4, 2), (64, 64, 4, 3), (64, 64, 8, 2), (64, 128, 4, 2), (64, 128, 8, 2), (128, 64, 4, 2),
        (128, 64, 8, 2), (128, 64, 8, 3), (128, 128, 8, 2), (128, 128, 8, 3), (128, 32, 4, 3), (128, 64, 4, 3))]
    cfgs += [(bm, bn, nw, ns, 1, ws) for ws in (0, 1) for bm, bn, nw, ns in (
        (64, 64, 4, 2), (128, 64, 4, 2), (128, 64, 4, 3), (128, 64, 8, 2), (128, 128, 4, 2), (128, 128, 8, 2),
        (128, 128, 8, 3))]
    for cfg in cfgs:
        try:
            t = bench(lambda: bigger_bird_flash_v6(q, k, v, idx, block_m=cfg[0], block_n=cfg[1], num_warps=cfg[2],
                                                   num_stages=cfg[3], tma=bool(cfg[4]), ws=bool(cfg[5]), **kw))
            row = {"kernel": "v6", "cfg": list(cfg), "s": t, "tflops": flops / t / 1e12}
        except Exception as exc:
            row = {"kernel": "v6", "cfg": list(cfg), "error": str(exc).splitlines()[0][:160]}
        rep["speed"].append(row)
        print("SPEED", json.dumps(row), flush=True)
    dflops = 4 * (n * (n + 1) // 2) * D * H
    t = bench(lambda: F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True, scale=D ** -0.5,
                                                     enable_gqa=True), 1)
    rep["dense"] = {"s": t, "tflops": dflops / t / 1e12}
    print("DENSE", json.dumps(rep["dense"]), flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{a.tag}.json").write_text(json.dumps(rep))


if __name__ == "__main__":
    main()
