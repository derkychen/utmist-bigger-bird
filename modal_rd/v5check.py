"""GPU check of kernels/bigger_bird_flash_v5.py against a float32 brute-force reference, plus a speed probe.

  modal run modal_rd/app.py --module modal_rd.v5check
"""
import math
import time

import torch

from kernels.bigger_bird_flash import bigger_bird_flash
from kernels.bigger_bird_flash_v5 import bigger_bird_flash_v5, build_pyramid
from modal_rd.budget_probe import pyr_ranges


def random_routes(H, n, C, S, W, nsel, gen):
    """[H, nc, nsel*64] whole aligned 64-token blocks lying before each chunk's earliest window (-1 = empty)."""
    nc = -(-n // C)
    out = torch.full((H, nc, nsel * 64), -1, dtype=torch.int32)
    for h in range(H):
        for c in range(nc):
            nvalid = max(0, (c * C - W + 1 - S) // 64)
            if nvalid <= 0:
                continue
            pick = torch.randperm(nvalid, generator=gen)[:nsel]
            toks = (S + pick[:, None] * 64 + torch.arange(64)).flatten()
            out[h, c, :toks.numel()] = toks.int()
    return out


def reference(q, k, v, routes, S, W, C, scale, groups, m, excl, summaries=True):
    H, n, d = q.shape
    out = torch.zeros(H, n, d)
    q, k, v = q.float().cpu(), k.float().cpu(), v.float().cpu()
    routes = routes.cpu()
    keypos = torch.arange(n)
    for h in range(H):
        K, V = k[h // groups], v[h // groups]
        for first in range(0, n, 64):
            qs = torch.arange(first, min(first + 64, n))
            e0 = max(first - W + 1 - S, 0) // 64 if summaries else 0
            wstart = S + 64 * e0 if summaries else None
            causal = keypos[None, :] <= qs[:, None]
            if summaries:
                win = (keypos[None, :] >= wstart)
            else:
                win = keypos[None, :] >= (qs[:, None] - W + 1)
            kept = causal & ((keypos[None, :] < S) | win)
            r = routes[h, first // C]
            r = r[r >= S]
            lim = torch.full_like(qs, wstart) if summaries else qs - W + 1
            rk = torch.zeros(len(qs), n, dtype=torch.bool)
            rk[:, r.long()] = True
            kept |= rk & (keypos[None, :] < lim[:, None]) & causal
            logits = (q[h, qs] @ K.T) * scale
            logits = logits.masked_fill(~kept, -float("inf"))
            vals = [V]
            if summaries and e0 > 0:
                s_, e_, ok = pyr_ranges(torch.tensor([e0]), m)
                sl, vm = [], []
                rset = set(int(x) for x in r if int(x) < wstart)
                for a, b, o in zip(s_[0].tolist(), e_[0].tolist(), ok[0].tolist()):
                    if not o:
                        continue
                    toks = [t for t in range(S + 64 * a, S + 64 * b) if not (excl and t in rset)]
                    if not toks:
                        continue
                    tk = torch.tensor(toks)
                    sl.append((q[h, qs] @ K[tk].mean(0)) * scale + math.log(len(toks)))
                    vm.append(V[tk].mean(0))
                if sl:
                    logits = torch.cat([logits, torch.stack(sl, 1)], 1)
                    vals.append(torch.stack(vm))
            p = logits.softmax(-1)
            out[h, qs] = p @ torch.cat(vals)
    return out


def check(n, W, C, nsel, m, excl, H=4, groups=2, d=128, S=64, seed=0):
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(H, n, d, generator=gen).bfloat16().cuda()
    k = torch.randn(H // groups, n, d, generator=gen).bfloat16().cuda()
    v = torch.randn(H // groups, n, d, generator=gen).bfloat16().cuda()
    # Correlate a few far blocks with the queries so routed and summary terms carry real mass.
    k[:, S:S + 512] += 0.5 * q[:: groups, -512:].mean(1, keepdim=True)
    scale = d ** -0.5 * 4
    routes = random_routes(H, n, C, S, W, nsel, gen).cuda()
    got = bigger_bird_flash_v5(q, k, v, routes, front=S, window=W, num_heads=H, route_chunk=C, kv_groups=groups,
                               scale=scale, summary=build_pyramid(k, v, S), summary_m=m, exclude=excl).float().cpu()
    ref = reference(q, k, v, routes, S, W, C, scale, groups, m, excl)
    err = (got - ref).abs().max().item()
    rel = ((got - ref).norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-6)).max().item()
    # Without summaries the v5 kernel must equal the original kernel.
    base = bigger_bird_flash(q, k, v, routes, front=S, window=W, num_heads=H, route_chunk=C, kv_groups=groups,
                             scale=scale).float().cpu()
    plain = bigger_bird_flash_v5(q, k, v, routes, front=S, window=W, num_heads=H, route_chunk=C, kv_groups=groups,
                                 scale=scale).float().cpu()
    return {"n": n, "W": W, "C": C, "nsel": nsel, "m": m, "excl": excl, "max_abs": err, "max_rel_row": rel,
            "plain_vs_v4_max_abs": (plain - base).abs().max().item()}


def speed(n, W=2048, C=256, nsel=16, m=62, H=32, groups=4, d=128, S=64):
    q = torch.randn(H, n, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(H // groups, n, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    gen = torch.Generator().manual_seed(1)
    nc = -(-n // C)
    routes = torch.full((H, nc, nsel * 64), -1, dtype=torch.int32)
    for c in range(nc):
        nvalid = max(0, (c * C - W + 1 - S) // 64)
        if nvalid:
            pick = torch.randint(0, nvalid, (H, nsel), generator=gen)
            pick = torch.sort(pick, -1).values
            routes[:, c] = (S + pick[..., None] * 64 + torch.arange(64)).flatten(1).int()
    routes = routes.cuda()
    res = {}
    for name, fn in (
            ("v4_kernel", lambda: bigger_bird_flash(q, k, v, routes, front=S, window=W, num_heads=H, route_chunk=C,
                                                    kv_groups=groups, scale=d ** -0.5)),
            ("v5_pyr_dc", lambda: bigger_bird_flash_v5(q, k, v, routes, front=S, window=W, num_heads=H, route_chunk=C,
                                                       kv_groups=groups, scale=d ** -0.5,
                                                       summary=build_pyramid(k, v, S), summary_m=m)),
            ("v5_pyr", lambda: bigger_bird_flash_v5(q, k, v, routes, front=S, window=W, num_heads=H, route_chunk=C,
                                                    kv_groups=groups, scale=d ** -0.5,
                                                    summary=build_pyramid(k, v, S), summary_m=m, exclude=True)),
            ("v3_kernel_w16k", lambda: bigger_bird_flash(q, k, v, routes[:, :1, :512].contiguous().expand(-1, 1, -1),
                                                         front=S, window=16384, num_heads=H, kv_groups=groups,
                                                         scale=d ** -0.5))):
        fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        res[name] = (time.perf_counter() - t0) / 3 * 1000
    return {"n": n, "ms_per_layer": res}


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    for args in ((4096, 512, 256, 4, 3, False), (4096, 512, 256, 4, 3, True), (6000, 1024, 256, 4, 62, True),
                 (6000, 1024, 256, 4, 62, False), (5000, 256, 128, 2, 5, True)):
        print("CHECK", check(*args), flush=True)
    for n in (65536, 262144, 1048576):
        print("SPEED", speed(n), flush=True)


if __name__ == "__main__" and len(__import__("sys").argv) == 1:
    main()


def real(nbytes=324000, layers=(2, 14, 28), tiles=6, heads=(0, 9, 22, 31)):
    """Kernel vs brute force on real Nemotron q/k/v (post-RoPE) for sampled tiles; also error vs dense with and
    without summaries, i.e. the per-layer claim behind v5, now through the kernel."""
    from transformers import AutoModelForCausalLM

    from modal_rd import attention as rd
    from modal_rd.budget_probe import BASE
    from modal_rd.cpu_embed import install_cpu_embedding
    from modal_rd.mlp_chunk import install_chunked_mlp
    from modal_rd.model_config import tokenize_prompt
    from modal_rd.niah import MODEL_PATH, load_tokenizer, prepare_task
    tok = load_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 low_cpu_mem_usage=True).cuda().eval()
    rd.install(model, "dense_rd", **{k: v for k, v in BASE.items() if k != "dense"})
    install_chunked_mlp(model, 8192)
    install_cpu_embedding(model)
    cap = {}
    orig = rd.RDAttention.exact_attention

    def spy(self, q, k, v, t, n):
        if self.layer_idx in layers and t == n:
            cap[self.layer_idx] = (self, q[0].clone(), k[0].clone(), v[0].clone())
        return orig(self, q, k, v, t, n)
    rd.RDAttention.exact_attention = spy
    rows, _ = prepare_task(tok, "niah_multikey_1", nbytes, 1)
    ids = tokenize_prompt(tok, rows[0]["text"], return_tensors="pt", truncation=False)["input_ids"].cuda()
    with torch.inference_mode():
        model(input_ids=ids, use_cache=False, logits_to_keep=1)
    rd.RDAttention.exact_attention = orig
    S, W, C = 64, 2048, 256
    for li, (attn, q, k, v) in sorted(cap.items()):
        n = k.shape[1]
        attn.route_mode, attn.route_block, attn.key_block, attn.block_score = "chunk", C, 64, "mean"
        attn.window, attn.vertical, attn.sink = W, 1024, S
        with torch.inference_mode():
            routes = attn.chunk_routes(q[None], k[None])
            common = dict(front=S, window=W, num_heads=attn.num_heads, route_chunk=C, kv_groups=attn.groups,
                          scale=attn.scaling)
            pyr = build_pyramid(k, v, S)
            o_plain = bigger_bird_flash_v5(q, k, v, routes, **common).float()
            o_dc = bigger_bird_flash_v5(q, k, v, routes, summary=pyr, **common).float()
            o_ex = bigger_bird_flash_v5(q, k, v, routes, summary=pyr, exclude=True, **common).float()
        firsts = torch.linspace(n // 4, n - 512, tiles).long().div(64, rounding_mode="floor") * 64
        stats = {"ref_vs_kernel_dc": [], "ref_vs_kernel_ex": [], "dense_err_plain": [], "dense_err_dc": [],
                 "dense_err_ex": [], "summary_mass": []}
        keypos = torch.arange(n, device=q.device)
        for h in heads:
            K, V = k[h // attn.groups].float(), v[h // attn.groups].float()
            for f in firsts.tolist():
                qs = torch.arange(f, f + 64, device=q.device)
                s = (q[h, qs].float() @ K.T) * attn.scaling
                s.masked_fill_(keypos[None] > qs[:, None], -float("inf"))
                od = s.softmax(-1) @ V
                for name, o in (("plain", o_plain), ("dc", o_dc), ("ex", o_ex)):
                    stats[f"dense_err_{name}"].append(((o[h, qs] - od).norm(dim=-1) / od.norm(dim=-1)).mean().item())
                for excl, o in ((False, o_dc), (True, o_ex)):
                    sub = reference_tile(q, k, v, routes, S, W, C, attn.scaling, attn.groups, 62, excl, h, f)
                    stats["ref_vs_kernel_" + ("ex" if excl else "dc")].append(
                        ((o[h, qs].cpu() - sub).norm(dim=-1) / sub.norm(dim=-1)).max().item())
                stats["summary_mass"].append(summary_mass(q, k, routes, S, W, C, attn.scaling, attn.groups, 62, h, f))
        print("REAL", {"layer": li, "n": n, **{k_: round(sum(v_) / len(v_), 5) for k_, v_ in stats.items()},
                       "max_ref_err": round(max(stats["ref_vs_kernel_dc"] + stats["ref_vs_kernel_ex"]), 5)}, flush=True)


def _tile_parts(q, k, v, routes, S, W, C, scale, groups, m, excl, h, first):
    """Exact logits/values and summary logits/values for one tile (float32, on the GPU)."""
    n = k.shape[1]
    keypos = torch.arange(n, device=q.device)
    K, V = k[h // groups].float(), v[h // groups].float()
    qs = torch.arange(first, min(first + 64, n), device=q.device)
    e0 = max(first - W + 1 - S, 0) // 64
    wstart = S + 64 * e0
    kept = (keypos[None] <= qs[:, None]) & ((keypos[None] < S) | (keypos[None] >= wstart))
    r = routes[h, first // C]
    r = r[(r >= S) & (r < wstart)].long()
    kept[:, r] = True
    logits = ((q[h, qs].float() @ K.T) * scale).masked_fill(~kept, -float("inf"))
    sl, vm = [], []
    if e0 > 0:
        s_, e_, ok = pyr_ranges(torch.tensor([e0], device=q.device), m)
        rmask = torch.zeros(n, dtype=torch.bool, device=q.device)
        rmask[r] = True
        for a, b, o in zip(s_[0].tolist(), e_[0].tolist(), ok[0].tolist()):
            if not o:
                continue
            sel = torch.arange(S + 64 * a, S + 64 * b, device=q.device)
            if excl:
                sel = sel[~rmask[sel]]
            if sel.numel() == 0:
                continue
            sl.append((q[h, qs].float() @ K[sel].mean(0)) * scale + math.log(sel.numel()))
            vm.append(V[sel].mean(0))
    return logits, V, (torch.stack(sl, 1) if sl else None), (torch.stack(vm) if vm else None)


def reference_tile(q, k, v, routes, S, W, C, scale, groups, m, excl, h, first):
    logits, V, sl, vm = _tile_parts(q, k, v, routes, S, W, C, scale, groups, m, excl, h, first)
    if sl is None:
        return (logits.softmax(-1) @ V).cpu()
    p = torch.cat([logits, sl], 1).softmax(-1)
    return (p[:, :V.shape[0]] @ V + p[:, V.shape[0]:] @ vm).cpu()


def summary_mass(q, k, routes, S, W, C, scale, groups, m, h, first):
    logits, V, sl, vm = _tile_parts(q, k, v_dummy(k), routes, S, W, C, scale, groups, m, False, h, first)
    if sl is None:
        return 0.0
    p = torch.cat([logits, sl], 1).softmax(-1)
    return p[:, V.shape[0]:].sum(-1).mean().item()


def v_dummy(k):
    return k


if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "--real":
    real()
