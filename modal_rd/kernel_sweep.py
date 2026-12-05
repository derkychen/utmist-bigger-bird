"""Launch-config sweep for kernels/bigger_bird_flash.py at v3 prefill shapes (one layer), against dense SDPA.

v3 at 1M on the B200 spends ~1.25 s per layer in the sparse kernel (~230 TFLOP/s) while dense SDPA runs at
~1.3 PFLOP/s, so the B200 speedup is kernel-limited. This times every (block_m, block_n, num_warps, num_stages)
on random Q/K/V laid out as the HF path lays them out ([n, H, d] storage viewed as [H, n, d]) and as contiguous
[H, n, d], checks each output against the default config, and prints the attention TFLOP/s.

  BB_GPU=B200 modal run modal_rd/app.py --module modal_rd.kernel_sweep --args "--n 1048576 --tag ks_b200"
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from kernels.bigger_bird_flash import bigger_bird_flash

RESULTS = Path("/vol/results/budget")


def bench(fn, reps):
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
    p.add_argument("--window", type=int, default=16384)
    p.add_argument("--vertical", type=int, default=512)
    p.add_argument("--front", type=int, default=64)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--dense", type=int, default=1)
    p.add_argument("--tag", required=True)
    a = p.parse_args()
    torch.manual_seed(0)
    H, Hk, d, n, W, R, S = 32, 8, 128, a.n, a.window, a.vertical, a.front
    scale = d ** -0.5
    dev = "cuda"
    q_hf = torch.randn(n, H, d, device=dev, dtype=torch.bfloat16).transpose(0, 1)
    k_hf = torch.randn(n, Hk, d, device=dev, dtype=torch.bfloat16).transpose(0, 1)
    v_hf = torch.randn(n, Hk, d, device=dev, dtype=torch.bfloat16).transpose(0, 1)
    far = n - W - S
    idx = torch.stack([torch.randperm(far, device=dev)[:R] + S for _ in range(H)]).sort(-1).values
    idx = idx.to(torch.int32)[:, None, :]
    keys = n * (S + W + R) - W * W // 2          # attended keys summed over queries (window ramp at the start)
    flops = 4 * keys * d * H
    rep = {"gpu": torch.cuda.get_device_name(0), "n": n, "window": W, "vertical": R, "front": S,
           "torch": torch.__version__, "rows": []}
    try:
        import triton
        rep["triton"] = triton.__version__
    except ImportError:
        pass

    def run(cfg, layout):
        bm, bn, nw, ns = cfg
        q, k, v = (q_hf, k_hf, v_hf) if layout == "hf" else (q_c, k_c, v_c)
        return bigger_bird_flash(q, k, v, idx, front=S, window=W, token_mask=None, route_chunk=None,
                                 num_heads=H, kv_groups=H // Hk, scale=scale, block_m=bm, block_n=bn,
                                 num_warps=nw, num_stages=ns)

    q_c, k_c, v_c = q_hf.contiguous(), k_hf.contiguous(), v_hf.contiguous()
    ref = run((64, 64, 4, 2), "hf")
    configs = list(itertools.product((64, 128), (32, 64, 128), (4, 8), (1, 2, 3, 4)))
    for layout in ("hf", "contig"):
        for cfg in configs:
            try:
                out = run(cfg, layout)
                err = max(float((out[h].float() - ref[h].float()).abs().max()) for h in range(H))
                del out
                t = bench(lambda: run(cfg, layout), a.reps)
                row = {"layout": layout, "block_m": cfg[0], "block_n": cfg[1], "num_warps": cfg[2],
                       "num_stages": cfg[3], "s": t, "tflops": flops / t / 1e12, "max_abs_err": err}
            except Exception as exc:          # out of shared memory / registers
                row = {"layout": layout, "block_m": cfg[0], "block_n": cfg[1], "num_warps": cfg[2],
                       "num_stages": cfg[3], "error": str(exc).splitlines()[0][:160]}
                torch.cuda.empty_cache()
            rep["rows"].append(row)
            print("SWEEP", json.dumps(row), flush=True)
    del q_c, k_c, v_c
    if a.dense:
        dflops = 4 * (n * (n + 1) // 2) * d * H
        q4, k4, v4 = q_hf[None], k_hf[None], v_hf[None]
        rep["dense"] = {}
        for name, backends in (("default", None), ("flash", [SDPBackend.FLASH_ATTENTION]),
                               ("cudnn", [SDPBackend.CUDNN_ATTENTION]), ("efficient", [SDPBackend.EFFICIENT_ATTENTION])):
            def dense():
                return F.scaled_dot_product_attention(q4, k4, v4, is_causal=True, scale=scale, enable_gqa=True)
            try:
                if backends is None:
                    t = bench(dense, 1)
                else:
                    with sdpa_kernel(backends):
                        t = bench(dense, 1)
                rep["dense"][name] = {"s": t, "tflops": dflops / t / 1e12}
            except Exception as exc:
                rep["dense"][name] = {"error": str(exc).splitlines()[0][:160]}
            print("DENSE", name, rep["dense"][name], flush=True)
    ok = [r for r in rep["rows"] if "s" in r and r["max_abs_err"] < 2e-2]
    ok.sort(key=lambda r: r["s"])
    base = next(r for r in rep["rows"] if r["layout"] == "hf" and (r["block_m"], r["block_n"], r["num_warps"],
                                                                     r["num_stages"]) == (64, 64, 4, 2))
    print("BASE", json.dumps(base))
    for r in ok[:8]:
        print("BEST", json.dumps(r), f"speedup_vs_default={base['s'] / r['s']:.2f}x")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{a.tag}.json").write_text(json.dumps(rep))


if __name__ == "__main__":
    main()
