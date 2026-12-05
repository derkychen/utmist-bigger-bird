"""Stage B of BUDGET_RD.md: dense vs Bigger Bird v3 from 128K to ~1M tokens, with CUDA-graph decode timing.

Arms (one model, switched in place, same prompts):
  dense     exact prefill in `--prefill-chunk`-token forwards (bottom-right causal SDPA over the growing cache)
            written straight into the graph decoder's full BF16 KV cache, then greedy CUDA-graph decode over
            the full cache. Chunking keeps activations small so a 1M full cache fits on one B200; the FLOPs
            are those of one dense causal pass.
  v3        sink 64 + window 16,384 + 512 routed + exact tail 256, single-pass sparse prefill into the same
            full cache and the same decode kernel (decode is exact). Skipped when the full cache plus the
            single-pass prefill activations would not fit (1M on a B200).
  v3_evict  v3 plus the paper's KV eviction (pool 8, keep 16K): each layer's cache is cut to sink + window +
            kept keys after its prefill, so decode reads ~33K keys per layer whatever n is.

Per prompt and arm: RULER string-match answer, KL(dense || arm) of the first answer token, prefill seconds,
steady decode ms/token (64 graph replays after the answer), peak GPU memory.

  BB_MODEL=nemotron BB_GPU=B200 modal run --detach modal_rd/app.py --module modal_rd.scale_1m \
      --args "--plan 648000:6,2592000:6,4900000:4 --tag b1_scale"

Stage C (`--lean`, 2M-4M tokens with the 4M checkpoint, BB_MODEL=nemotron4m): every arm prefills through
modal_rd.lean_prefill (one residual stream + one layer's Q/K/V live), dense is a single-pass no-cache prefill
(first-token logits: the KL reference), and only eviction arms decode. `--lean-check-bytes` first compares the lean
path with the HF path (dense logits; v3_evict and v3sqrt_evict logits, kept keys and 16 greedy tokens).
"""
import argparse
import inspect
import json
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from modal_rd import attention as rd
from modal_rd import graph_decode as gd

RESULTS = Path("/vol/results/budget")
V3 = {"dense": False, "sink": 64, "window": 16384, "vertical": 512, "vertical_sqrt": 0.0, "n_route": 64,
      "route_pool": "mean", "route_queries": "last", "exact_tail": 256, "vertical_scope": 0,
      "route_mode": "shared", "kv_evict": False}
ARMS = {
    "dense": {**V3, "dense": True},
    "v3": V3,
    "v3_evict": {**V3, "kv_evict": True, "evict_pool": 8, "evict_keep": 16384},
    # v5t: window 2K + 2K tokens per 64-query tile from the linear coarse-to-fine router (modal_rd/routing_v5.py).
    "v5t": {**V3, "window": 2048, "vertical": 2048, "route_mode": "tile2"},
}
# Length-dependent v3 (the budget schedule question): window and routed keys grow like sqrt(n), equal to v3 at 128K.
ARMS["v3sqrt_evict"] = {**ARMS["v3_evict"], "window_pow": 0.5, "budget_ref": 131072, "vertical_sqrt": 512 / 131072 ** 0.5}
ARMS["v3w32k_evict"] = {**ARMS["v3_evict"], "window": 32768}
# 4M diagnosis (stage C): keep more keys, pool further after each high-scoring key, or score keys by the max (not mean)
# exact attention of the last 64 queries.
ARMS["v3_evict_k64k"] = {**ARMS["v3_evict"], "evict_keep": 65536}
ARMS["v3_evict_p16"] = {**ARMS["v3_evict"], "evict_pool": 16}
ARMS["v3_evict_obsmax"] = {**ARMS["v3_evict"], "evict_obs": 64, "evict_obs_max": True}
# Routed keys only for the final `vertical_scope` queries (the question region): needle tokens no longer attend to the
# other needles through the question's routed set (shared-route contamination hypothesis, stage C).
ARMS["v3_scope"] = {**ARMS["v3_evict"], "vertical_scope": 4096}
ARMS["v3sqrt_scope"] = {**ARMS["v3sqrt_evict"], "vertical_scope": 4096}
FULL_CACHE_SPARSE = ("v3", "v5t")      # single-pass sparse prefill into the full cache
TIMING_STEPS = 64
KERNEL = {}                            # --kernel block_m,block_n,num_warps,num_stages for every sparse arm
GiB = 1024 ** 3


# Every RDAttention constructor default: set_arm starts from these so no setting leaks from the previous arm
# (e.g. window_pow from v3sqrt_evict into v3_evict, which only lists the V3 keys).
ATTN_DEFAULTS = {k: p.default for k, p in inspect.signature(rd.RDAttention.__init__).parameters.items()
                 if p.default is not inspect.Parameter.empty}


def set_arm(model, cfg):
    for layer in model.model.layers:
        for k, v in {**ATTN_DEFAULTS, **cfg, **KERNEL}.items():
            setattr(layer.self_attn, k, v)


def free_decoders():
    gd._DECODERS.clear()
    torch.cuda.empty_cache()


def no_mask(*args, **kwargs):
    """RDAttention ignores the HF mask; skipping it avoids a [t, n] boolean mask per chunk."""
    return None


def install_no_mask():
    import transformers.models.llama.modeling_llama as ml
    for name in ("create_causal_mask", "create_sliding_window_causal_mask"):
        if hasattr(ml, name):
            setattr(ml, name, no_mask)


def kv_bytes(model, n):
    c = model.config
    d = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return 2 * c.num_hidden_layers * c.num_key_value_heads * d * 2 * n


@torch.inference_mode()
def chunked_prefill(model, ids, capacity_extra, chunk):
    """Dense prefill `chunk` tokens at a time into a fresh full-cache graph decoder."""
    n = ids.shape[1]
    dec = gd.decoder_for(model, n + capacity_extra)
    cache = dec.buffer_cache()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        pos = torch.arange(s, e, device=ids.device)[None]
        out = model(input_ids=ids[:, s:e], position_ids=pos, past_key_values=cache, use_cache=True,
                    logits_to_keep=1)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0
    dec.load(cache, n, out.logits[0, -1].argmax().item())
    del cache
    return dec, out, prefill_s


@torch.inference_mode()
def run_arm(model, ids, arm, max_new, eos, chunk):
    free_decoders()
    torch.cuda.reset_peak_memory_stats()
    extra = max_new + TIMING_STEPS + 8
    if arm == "dense":
        dec, out, prefill_s = chunked_prefill(model, ids, extra, chunk)
    else:
        dec, out, prefill_s = gd.graph_prefill(model, ids, extra)
    logp = out.logits[0, -1].float().log_softmax(-1)
    del out
    return decode_timed(dec, logp, prefill_s, max_new, eos)


@torch.inference_mode()
def decode_timed(dec, logp, prefill_s, max_new, eos):
    """Greedy answer from a loaded decoder, then TIMING_STEPS graph replays for the steady decode speed."""
    first = int(logp.argmax())
    toks, steps, gen_s = [first], 0, 0.0
    if first not in eos and max_new > 1:
        if dec.graph is None:
            dec.capture()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        more, steps = dec.generate(max_new - 1, eos, 8)
        torch.cuda.synchronize()
        gen_s = time.perf_counter() - t0
        toks += more
    # Steady-state decode speed: TIMING_STEPS more graph replays (content irrelevant, cache keeps growing).
    if dec.graph is None:
        dec.capture()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    dec.run(TIMING_STEPS)
    torch.cuda.synchronize()
    decode_ms = (time.perf_counter() - t0) / TIMING_STEPS * 1000
    cache_len = int(dec.length)
    peak = torch.cuda.max_memory_allocated() / 1e9
    free_decoders()
    return {"ids": toks, "logp": logp, "prefill_s": prefill_s, "gen_steps": steps, "gen_s": gen_s,
            "decode_ms_per_token": decode_ms, "decode_cache_len": cache_len, "peak_gb": peak}


@torch.inference_mode()
def run_lean(model, ids, arm, max_new, eos, chunk):
    """Stage C: lean prefill (modal_rd.lean_prefill); dense is prefill-only, eviction arms decode."""
    from modal_rd.lean_prefill import lean_prefill
    free_decoders()
    torch.cuda.reset_peak_memory_stats()
    cache, logits, prefill_s = lean_prefill(model, ids, chunk=chunk, dense=arm == "dense")
    logp = logits.log_softmax(-1)
    del logits
    if cache is None:
        return {"ids": [int(logp.argmax())], "logp": logp, "prefill_s": prefill_s, "gen_steps": 0, "gen_s": 0.0,
                "decode_ms_per_token": float("nan"), "decode_cache_len": 0, "prefill_only": True,
                "peak_gb": torch.cuda.max_memory_allocated() / 1e9}
    m = cache.layers[0].keys.shape[-2]
    dec = gd.decoder_for(model, m + max_new + TIMING_STEPS + 16)
    dec.load(cache, ids.shape[1], int(logp.argmax()))
    del cache
    return decode_timed(dec, logp, prefill_s, max_new, eos)


@torch.inference_mode()
def dense_forced(model, tokenizer, ids, chunk, gens, gold, dense=True):
    """Dense answer without a KV cache: one single-pass dense prefill over prompt + forced continuation, reading the
    argmax at every forced position (teacher forcing). If every argmax equals the forced token, greedy dense decoding
    produces exactly that continuation. The continuation is the first sparse arm's answer prefix (text before its first
    digit, e.g. " " or " The answer is: ") followed by the gold value and ".". At the value's first token the log-probs
    of the gold value and of each sparse arm's (different) value show which needle dense retrieves.
    With dense=False the current (eviction) arm prefills instead: the forced positions lie in its exact tail, so they
    attend over every sparse-prefilled key without eviction; that separates prefill errors from eviction errors.
    Returns (first-position log-probs for KL, report)."""
    from modal_rd.lean_prefill import lean_prefill
    import re as _re
    first = next((g for g in gens.values() if _re.search(r"\d", g)), " ")
    prefix = first[:_re.search(r"\d", first).start()] if _re.search(r"\d", first) else " "
    forced = tokenizer(prefix + gold + ".", add_special_tokens=False)["input_ids"]
    vpos = len(tokenizer(prefix, add_special_tokens=False)["input_ids"])
    full = torch.cat([ids, torch.tensor([forced[:-1]], device=ids.device)], 1)
    torch.cuda.reset_peak_memory_stats()
    cache, logits, prefill_s = lean_prefill(model, full, chunk=chunk, dense=dense, last=len(forced))
    del cache
    logp = logits.log_softmax(-1)
    argmax = logp.argmax(-1).tolist()
    rep = {"forced_text": prefix + gold + ".", "forced": forced, "argmax": argmax,
           "argmax_text": tokenizer.decode(argmax), "generates_forced": argmax == forced,
           "first_mismatch": next((i for i, (a, b) in enumerate(zip(argmax, forced)) if a != b), None),
           "value_pos": vpos, "prefill_s": prefill_s, "peak_gb": torch.cuda.max_memory_allocated() / 1e9}
    if vpos < len(forced):
        lp = logp[vpos]
        rep["gold_value_logp"] = float(lp[forced[vpos]])
        rep["alt_value_logp"] = {}
        for arm, g in gens.items():
            m = _re.search(r"\d[\w-]*", g)
            if m and m.group(0) != gold:
                tok = tokenizer(prefix + m.group(0), add_special_tokens=False)["input_ids"][vpos]
                rep["alt_value_logp"][arm] = {"value": m.group(0), "logp": float(lp[tok])}
    return logp[0], rep


@torch.inference_mode()
def lean_check(model, ids, chunk):
    """The lean path must reproduce the HF path: dense logits, and for the eviction arms the logits, the kept keys
    of every layer and 16 greedy tokens."""
    from modal_rd.lean_prefill import lean_prefill
    n = ids.shape[1]
    rep = {"tokens": n}
    set_arm(model, ARMS["dense"])
    ref = prefill_only(model, ids)["logp"]
    _, got, _ = lean_prefill(model, ids, chunk=chunk, dense=True)
    got = got.log_softmax(-1)
    rep["dense"] = {"max_abs_logp_diff": float((ref - got).abs().max()), "same_argmax": bool(ref.argmax() == got.argmax()),
                    "kl": float((ref.exp() * (ref - got)).sum())}
    for arm in ("v3_evict", "v3sqrt_evict"):
        set_arm(model, ARMS[arm])
        free_decoders()
        dec, out, _ = gd.graph_prefill(model, ids, 40)
        ref = out.logits[0, -1].float().log_softmax(-1)
        del out
        kept_ref = [layer.self_attn.kept.clone() for layer in model.model.layers]
        toks_ref = dec.generate(16, ())[0]
        free_decoders()
        cache, got, _ = lean_prefill(model, ids, chunk=chunk)
        got = got.log_softmax(-1)
        same_kept = all(torch.equal(a, layer.self_attn.kept) for a, layer in zip(kept_ref, model.model.layers))
        dec = gd.decoder_for(model, cache.layers[0].keys.shape[-2] + 48 + 4096)    # graph_prefill's capacity
        dec.load(cache, n, int(got.argmax()))
        del cache
        toks = dec.generate(16, ())[0]
        free_decoders()
        rep[arm] = {"max_abs_logp_diff": float((ref - got).abs().max()), "same_argmax": bool(ref.argmax() == got.argmax()),
                    "kl": float((ref.exp() * (ref - got)).sum()), "same_kept": same_kept, "same_tokens_16": toks == toks_ref,
                    "tokens_ref": toks_ref, "tokens_lean": toks,
                    "window": model.model.layers[0].self_attn.scaled_window(n) if ARMS[arm].get("window_pow") else
                    ARMS[arm]["window"]}
    return rep


@torch.inference_mode()
def prefill_only(model, ids):
    """No-cache single forward: first-token distribution and prefill time only (no generation, no decode)."""
    free_decoders()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(input_ids=ids, use_cache=False, logits_to_keep=1)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0
    logp = out.logits[0, -1].float().log_softmax(-1)
    return {"ids": [int(logp.argmax())], "logp": logp, "prefill_s": prefill_s, "gen_steps": 0, "gen_s": 0.0,
            "decode_ms_per_token": float("nan"), "decode_cache_len": 0, "prefill_only": True,
            "peak_gb": torch.cuda.max_memory_allocated() / 1e9}


def kl_vs_dense(dense_logp, logp):
    return {"kl_first": float((dense_logp.exp() * (dense_logp - logp)).sum()),
            "top1_agree": bool(dense_logp.argmax() == logp.argmax())}


def score(gen, answers):
    flat = re.sub(r"\s", "", gen)
    hits = [a in flat for a in answers]
    return all(hits), sum(hits) / len(hits)


@torch.inference_mode()
def check_chunked(model, tokenizer, prompt_ids, chunk):
    """Chunked dense prefill must match single-pass dense prefill (last logits, greedy tokens)."""
    set_arm(model, ARMS["dense"])
    free_decoders()
    dec, out, _ = gd.graph_prefill(model, prompt_ids, 32)
    ref = out.logits[0, -1].float()
    ref_toks = dec.generate(16, ())[0]
    free_decoders()
    dec, out, _ = chunked_prefill(model, prompt_ids, 32, chunk)
    got = out.logits[0, -1].float()
    got_toks = dec.generate(16, ())[0]
    free_decoders()
    return {"tokens": prompt_ids.shape[1], "chunk": chunk, "max_abs_logit_diff": float((ref - got).abs().max()),
            "same_argmax": bool(ref.argmax() == got.argmax()), "same_tokens_16": ref_toks == got_toks}


def main():
    from transformers import AutoModelForCausalLM

    from modal_rd.cpu_embed import install_cpu_embedding
    from modal_rd.eval_niah import eos_ids
    from modal_rd.inplace_residual import install_inplace_residual
    from modal_rd.mlp_chunk import install_chunked_mlp
    from modal_rd.model_config import MAX_CONTEXT, model_metadata, tokenize_prompt
    from modal_rd.niah import MODEL_PATH, load_tokenizer, prepare_task

    p = argparse.ArgumentParser()
    p.add_argument("--task", default="niah_multikey_1")
    p.add_argument("--plan", default="648000:6,2592000:6,4900000:4", help="bytes:count,...")
    p.add_argument("--arms", default="dense,v3,v3_evict")
    p.add_argument("--depth", type=float, default=0.5)
    p.add_argument("--max-new", type=int, default=48)
    p.add_argument("--prefill-chunk", type=int, default=65536)
    p.add_argument("--dense-mode", default="chunked", choices=["chunked", "single"],
                   help="single: dense is one no-cache forward (fair prefill time, first-token logits only)")
    p.add_argument("--mlp-chunk", type=int, default=8192)
    p.add_argument("--check-bytes", type=int, default=160000, help="chunked-vs-single dense check + warm-up prompt")
    p.add_argument("--mem-gib", type=float, default=0, help="usable GPU GiB (0 = device total)")
    p.add_argument("--lean", action="store_true", help="stage C: lean layer-by-layer prefill for every arm")
    p.add_argument("--lean-chunk", type=int, default=65536)
    p.add_argument("--lean-check-bytes", type=int, default=1296000, help="lean-vs-HF check prompt (0 = skip)")
    p.add_argument("--start", type=int, default=0, help="first prompt index of every plan length")
    p.add_argument("--dense-prompts", type=int, default=1 << 30, help="dense runs on the first k prompts per length")
    p.add_argument("--kernel", default="", help="block_m,block_n,num_warps,num_stages for the sparse kernel")
    p.add_argument("--kernel-impl", default="v3", choices=["v3", "v6", "v6tma"], help="sparse prefill kernel")
    p.add_argument("--sparse-forced", default="",
                   help="arms (comma list) followed by a teacher-forced pass of that arm (prefill vs eviction diagnosis)")
    p.add_argument("--dense-forced", action="store_true",
                   help="lean dense = teacher-forced pass over the sparse answer prefix + gold value (dense answer check)")
    p.add_argument("--tag", required=True)
    a = p.parse_args()
    if a.kernel:
        KERNEL.update(zip(("block_m", "block_n", "num_warps", "num_stages"), map(int, a.kernel.split(","))))
    KERNEL["kernel_impl"], KERNEL["kernel_tma"] = a.kernel_impl[:2], a.kernel_impl == "v6tma"

    tokenizer = load_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 low_cpu_mem_usage=True).cuda().eval()
    rd.install(model, "vs", **{k: v for k, v in V3.items() if k != "dense"})
    install_chunked_mlp(model, a.mlp_chunk)
    install_cpu_embedding(model)
    install_inplace_residual(model)
    install_no_mask()
    eos = eos_ids(model)
    arms = a.arms.split(",")
    total = a.mem_gib * GiB if a.mem_gib else torch.cuda.get_device_properties(0).total_memory
    weights = torch.cuda.memory_allocated()

    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS / f"{a.tag}.json"
    report = {**model_metadata(), "stage": "B", "task": a.task, "depth": a.depth, "arms": {k: ARMS[k] for k in arms},
              "prefill_chunk": a.prefill_chunk, "dense_mode": a.dense_mode, "max_new": a.max_new,
              "timing_steps": TIMING_STEPS, "lean": a.lean, "kernel": KERNEL, "start": a.start,
              "gpu": torch.cuda.get_device_name(0), "gpu_total_gib": total / GiB, "torch": torch.__version__,
              "rows": [], "skipped": []}

    def save():
        out_path.write_text(json.dumps(report))

    if a.lean and a.lean_check_bytes:
        rows, _ = prepare_task(tokenizer, a.task, a.lean_check_bytes, 1, depth=a.depth)
        ids = tokenize_prompt(tokenizer, rows[0]["text"], return_tensors="pt", truncation=False)["input_ids"].cuda()
        report["lean_check"] = lean_check(model, ids, a.lean_chunk)
        print("LEAN_CHECK", json.dumps(report["lean_check"]), flush=True)
        save()
        bad = [k for k, v in report["lean_check"].items() if isinstance(v, dict) and not v["same_argmax"]]
        if bad:
            raise RuntimeError(f"lean prefill disagrees with the HF path: {bad}")
    # Correctness gate + warm-up (Triton compiles, cuBLAS heuristics) on a short prompt, untimed.
    rows, _ = prepare_task(tokenizer, a.task, a.check_bytes, 1, depth=a.depth)
    ids = tokenize_prompt(tokenizer, rows[0]["text"], return_tensors="pt", truncation=False)["input_ids"].cuda()
    if not a.lean:
        report["chunk_check"] = check_chunked(model, tokenizer, ids, max(4096, ids.shape[1] // 4))
        report["chunk_backend"] = rd.CHUNK_BACKEND
        print("CHUNK_CHECK", report["chunk_check"], "backend", rd.CHUNK_BACKEND, flush=True)
        if not report["chunk_check"]["same_argmax"]:
            save()
            raise RuntimeError("chunked dense prefill disagrees with single-pass dense prefill")
    for arm in arms:
        set_arm(model, ARMS[arm])
        if a.lean:
            run_lean(model, ids, arm, 8, eos, a.lean_chunk)
        else:
            run_arm(model, ids, arm, 8, eos, a.prefill_chunk)
            prefill_only(model, ids)
    save()

    for part in a.plan.split(","):
        nbytes, count = map(int, part.split(":"))
        rows, skipped = prepare_task(tokenizer, a.task, nbytes, count, depth=a.depth, start=a.start)
        for j, row in enumerate(rows):
            ids = tokenize_prompt(tokenizer, row["text"], return_tensors="pt", truncation=False)["input_ids"].cuda()
            n = ids.shape[1]
            rec = {"bytes": nbytes, "idx": row["idx"], "tokens": n, "answers": row["answers"],
                   "skipped_ambiguous": skipped, "results": {}}
            if n + a.max_new + TIMING_STEPS + 8 > MAX_CONTEXT:
                report["skipped"].append({**{k: rec[k] for k in ("bytes", "idx", "tokens")}, "why": "context"})
                continue
            dense_logp, pending = None, {}
            # Dense first (KL reference); in lean mode dense last, so the sparse results land before the slow dense
            # pass, and their KL is filled in from the kept first-token distributions afterwards.
            for arm in sorted(arms, key=lambda x: (x == "dense") == a.lean):
                if arm == "dense" and j >= a.dense_prompts:
                    continue
                if a.lean and arm != "dense" and not ARMS[arm].get("kv_evict"):
                    rec["results"][arm] = {"skipped": "lean mode keeps no full sparse cache"}
                    continue
                # Full-cache sparse arms need the whole cache plus single-pass prefill activations (~56 GB per 1M
                # tokens). When that does not fit, v5t runs prefill only (first-token KL / top-1 vs dense); v3 is
                # skipped (v3_evict covers it).
                too_big = weights + kv_bytes(model, n) + 60e9 * n / 1e6 > 0.97 * total
                if arm == "v3" and too_big and not a.lean:
                    rec["results"][arm] = {"skipped": "full cache + single-pass prefill does not fit"}
                    continue
                set_arm(model, ARMS[arm])
                try:
                    if a.lean and arm == "dense" and a.dense_forced:
                        gens = {k: v["generated"] for k, v in rec["results"].items() if "generated" in v}
                        logp_first, forced_rep = dense_forced(model, tokenizer, ids, a.lean_chunk, gens, row["answers"][0])
                        r = {"ids": [int(logp_first.argmax())], "logp": logp_first, "prefill_s": forced_rep["prefill_s"],
                             "gen_steps": 0, "gen_s": 0.0, "decode_ms_per_token": float("nan"), "decode_cache_len": 0,
                             "prefill_only": True, "peak_gb": forced_rep["peak_gb"], "forced": forced_rep}
                        print("FORCED", json.dumps({k: v for k, v in forced_rep.items() if k not in ("forced", "argmax")}),
                              flush=True)
                    elif a.lean:
                        r = run_lean(model, ids, arm, a.max_new, eos, a.lean_chunk)
                    elif (arm in FULL_CACHE_SPARSE and too_big) or (arm == "dense" and a.dense_mode == "single"):
                        r = prefill_only(model, ids)
                    else:
                        r = run_arm(model, ids, arm, a.max_new, eos, a.prefill_chunk)
                except torch.cuda.OutOfMemoryError as exc:
                    free_decoders()
                    rec["results"][arm] = {"oom": str(exc)[:200]}
                    print(f"OOM tok={n} arm={arm}", flush=True)
                    continue
                gen = tokenizer.decode(r.pop("ids"), skip_special_tokens=True)
                logp = r.pop("logp")
                exact, partial = score(gen, row["answers"])
                if arm == "dense":
                    dense_logp = logp
                    for other, lp in pending.items():
                        rec["results"][other].update(kl_vs_dense(dense_logp, lp))
                        print(f"B tok={n} idx={row['idx']} arm={other} kl={rec['results'][other]['kl_first']:.4f} "
                              f"top1_agree={rec['results'][other]['top1_agree']}", flush=True)
                if dense_logp is not None:
                    r.update(kl_vs_dense(dense_logp, logp))
                else:
                    pending[arm] = logp
                rec["results"][arm] = {"exact": exact, "partial": partial, "generated": gen, **r}
                if a.lean and arm in a.sparse_forced.split(","):
                    _, frep = dense_forced(model, tokenizer, ids, a.lean_chunk, {arm: gen}, row["answers"][0], dense=False)
                    rec["results"][arm]["forced"] = frep
                    print("SFORCED", arm, json.dumps({k: v for k, v in frep.items() if k not in ("forced", "argmax")}),
                          flush=True)
                print(f"B tok={n} idx={row['idx']} arm={arm} exact={exact} kl={r.get('kl_first', 0):.4f} "
                      f"prefill={r['prefill_s']:.1f}s decode={r['decode_ms_per_token']:.2f}ms/tok "
                      f"cache={r['decode_cache_len']} peak={r['peak_gb']:.1f}GB gen={gen[:40]!r}", flush=True)
                save()
            report["rows"].append(rec)
            save()
    print("DONE", out_path, flush=True)


if __name__ == "__main__":
    main()
