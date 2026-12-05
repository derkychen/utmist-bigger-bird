"""Summarise budget_probe results into markdown tables (theory checks P3-P5 and the e2e ladder).

  modal volume get bb-vol results/budget ~/scratch/budget
  python -m modal_rd.budget_report ~/scratch/budget/s1.json ~/scratch/budget/e1.json ...
"""
import json
import math
import statistics as st
import sys
from collections import defaultdict


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def ktok(n):
    return f"{n / 1024:.0f}K"


def stats_tables(rep):
    rows = rep["rows"]
    by_n = defaultdict(list)
    for r in rows:
        by_n[r["bytes"]].append(r)
    out = []
    lens = sorted(by_n)
    ntok = {b: mean([r["tokens"] for r in by_n[b]]) for b in lens}

    def agg(b, field, key):
        vals = []
        for r in by_n[b]:
            for layer in r["layers"]:
                v = layer.get(field, {}).get(key)
                if v:
                    vals.append(mean(v))
        return mean(vals)

    # P3 locality: epsilon_base vs n
    out.append("### P3: dropped mass with sink + window only (mean over layers, heads, positions)\n")
    ws = [str(w) for w in rep["windows"]]
    out.append("| tokens | " + " | ".join(f"W={int(w) // 1024}K" for w in ws) + " |")
    out.append("|---|" + "---:|" * len(ws))
    for b in lens:
        out.append(f"| {ktok(ntok[b])} | " + " | ".join(f"{agg(b, 'eps_base', w):.3f}" for w in ws) + " |")

    # Distance profile and beta fit (non-sink mass per log bin / bin width)
    edges = rep["dist_edges"]
    out.append("\n### P3: non-sink attention mass by distance (mean over layers and heads)\n")
    labels = ["0"] + [f"{a}-{b}" for a, b in zip(edges[:-1], edges[1:])]
    out.append("| tokens | sink | " + " | ".join(labels) + " | beta fit (64..16K) |")
    out.append("|---|---:|" + "---:|" * len(labels) + "---:|")
    for b in lens:
        prof = [0.0] * len(labels)
        cnt, sink = 0, []
        for r in by_n[b]:
            for layer in r["layers"]:
                for h in layer["local"]:
                    prof = [p + x for p, x in zip(prof, h)]
                    cnt += 1
                sink.append(mean(layer["sink"]))
        prof = [p / cnt for p in prof]
        # density per token in each bin -> log-log slope over bins between 64 and 16K
        pts = []
        for j, (a, c) in enumerate(zip(edges[:-1], edges[1:])):
            if a >= 64 and c <= 16384 and prof[j + 1] > 0:
                pts.append((math.log(math.sqrt(a * c)), math.log(prof[j + 1] / (c - a))))
        beta = float("nan")
        if len(pts) >= 2:
            mx, my = mean([p[0] for p in pts]), mean([p[1] for p in pts])
            beta = -sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
        out.append(f"| {ktok(ntok[b])} | {mean(sink):.3f} | " + " | ".join(f"{p:.3f}" for p in prof) + f" | {beta:.2f} |")

    # P4 routing: routed vs oracle at W=2K
    out.append("\n### P4: dropped mass with routed keys, router vs oracle (W=2K)\n")
    blocks = rep.get("blocks", [])
    out.append("| tokens | R | sink+window only | oracle | shared Q_r=16 | Q_r=64 | Q_r=256 | "
               + " | ".join(f"block {B}" for B in blocks) + " |")
    out.append("|---|---:|---:|---:|---:|---:|---:|" + "---:|" * len(blocks))
    for b in lens:
        base = agg(b, "eps_base", "2048")
        for R in rep["routed"]:
            o = agg(b, "eps_oracle", f"2048_{R}")
            rs = [agg(b, "eps_route", f"{q}_2048_{R}") for q in rep["probes"]]
            bs = [agg(b, "eps_block", f"{B}_2048_{R}") for B in blocks]
            out.append(f"| {ktok(ntok[b])} | {R} | {base:.3f} | {o:.3f} | " + " | ".join(f"{x:.3f}" for x in rs + bs) + " |")

    # P4 needle rank, P5 dilution
    out.append("\n### P4/P5: needle rank under the router and dense needle mass at the last prompt token\n")
    out.append("| tokens | rank median Q_r=16 | Q_r=64 | Q_r=256 | top-heads rank (Q_r=64) | dense needle mass (top-8 heads) |")
    out.append("|---|---:|---:|---:|---:|---:|")
    for b in lens:
        med, top_rank, mass = defaultdict(list), [], []
        for r in by_n[b]:
            for layer in r["layers"]:
                nm = layer["needle_mass_last"]
                order = sorted(range(len(nm)), key=lambda h: -nm[h])[:8] if nm else []
                mass += [nm[h] for h in order]
                for q in rep["probes"]:
                    ranks = layer["needle_rank"].get(f"{q}_2048")
                    if ranks:
                        med[q] += ranks
                        if q == 64:
                            top_rank += [ranks[h] for h in order]
        cells = [f"{st.median(med[q]):.0f}" if med[q] else "-" for q in rep["probes"]]
        tr = f"{st.median(top_rank):.0f}" if top_rank else "-"
        out.append(f"| {ktok(ntok[b])} | " + " | ".join(cells) + f" | {tr} | {mean(mass):.3f} |")
    return "\n".join(out)


def pyr_slots(e0, m):
    """Number of block-pyramid summary slots for a far region of e0 base blocks (same rule as the v5 kernel)."""
    E, lvl, total = e0, 0, 0
    while E > 0:
        size = 1 << lvl
        t = E - m * size
        En = (t // (2 * size)) * 2 * size if t > 0 else 0
        total += (E - En) // size
        E, lvl = En, lvl + 1
    return total


def keys_per_query(c, n):
    """Approximate keys (and summary slots) per mid/late query: sink + window + routed (+ pyramid slots)."""
    if c.get("dense"):
        return "all"
    w, r = c.get("window", 16384), c.get("vertical", 512)
    k = 64 + w + r
    if c.get("summary", "none") != "none":
        k += 32 + pyr_slots(max(0, int(n) - w - 64) // 64, c.get("summary_m", 62))
    return str(k)


def e2e_table(rep):
    names = [c["name"] for c in rep["configs"]]
    by_n = defaultdict(list)
    for r in rep["rows"]:
        by_n[r["bytes"]].append(r)
    out = ["| tokens | config | keys/query | exact | KL first token (mean) | top-1 agree | prefill (s) | decode (ms/tok) |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    cfgs = {c["name"]: c for c in rep["configs"]}
    for b in sorted(by_n):
        rows = by_n[b]
        n = mean([r["tokens"] for r in rows])
        for name in names:
            res = [r["results"][name] for r in rows if name in r["results"]]
            c = cfgs[name]
            keys = keys_per_query(c, n)
            out.append(f"| {ktok(n)} | {name} | {keys} | {sum(x['exact'] for x in res)}/{len(res)} | "
                       f"{mean([x.get('kl_first') for x in res]):.4f} | "
                       f"{sum(bool(x.get('top1_agree')) for x in res)}/{len(res)} | "
                       f"{mean([x['prefill_s'] for x in res]):.2f} | {mean([x['decode_ms_per_token'] for x in res]):.2f} |")
    return "\n".join(out)


def outerr_table(rep):
    names = [d[0] for d in rep["designs"]]
    by_n = defaultdict(list)
    for r in rep["rows"]:
        by_n[r["bytes"]].append(r)
    out = ["Relative attention-output error ||o~ - o|| / ||o|| at sampled mid-prompt queries "
           "(mean over layers, heads, positions; median over layers in brackets)\n",
           "| tokens | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for b in sorted(by_n):
        rows = by_n[b]
        n = mean([r["tokens"] for r in rows])
        cells = []
        for name in names:
            per_layer = []
            for li in range(len(rows[0]["layers"])):
                vals = [mean(r["layers"][li]["relerr"][name]) for r in rows if name in r["layers"][li]["relerr"]]
                if vals:
                    per_layer.append(mean(vals))
            cells.append(f"{mean(per_layer):.3f} [{st.median(per_layer):.3f}]" if per_layer else "-")
        out.append(f"| {ktok(n)} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def scale_table(rep):
    """modal_rd.scale_1m (stage B): per length and arm."""
    by_n = defaultdict(list)
    for r in rep["rows"]:
        by_n[r["bytes"]].append(r)
    arms = list(rep["arms"])
    dmode = ("single-pass dense prefill without a cache (fair prefill baseline; first token only)"
             if rep.get("dense_mode") == "single" else
             f"chunked dense prefill ({rep['prefill_chunk']} tokens/forward, full cache; not a fair prefill baseline)")
    out = [f"GPU {rep['gpu']}, {dmode}, "
           f"decode = mean of {rep['timing_steps']} CUDA-graph steps after the answer\n",
           "| tokens | arm | exact | KL first token | prefill (s) | speedup vs dense | decode (ms/tok) | decode cache (tokens) | peak GB |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for b in sorted(by_n):
        rows = by_n[b]
        n = mean([r["tokens"] for r in rows])
        dense_pre = mean([r["results"].get("dense", {}).get("prefill_s") for r in rows])
        for arm in arms:
            res = [r["results"][arm] for r in rows if "exact" in r["results"].get(arm, {})]
            if not res:
                why = next((r["results"][arm] for r in rows if arm in r["results"]), {})
                out.append(f"| {ktok(n)} | {arm} | - | - | - | - | - | - | {next(iter(why.values()), '-') if why else '-'} |")
                continue
            pre = mean([x["prefill_s"] for x in res])
            if all(x.get("prefill_only") for x in res):
                out.append(f"| {ktok(n)} | {arm} (prefill only) | top-1 {sum(bool(x.get('top1_agree')) for x in res)}/"
                           f"{len(res)} | {mean([x.get('kl_first') for x in res]):.4f} | {pre:.1f} | "
                           f"{dense_pre / pre:.2f}x | - | - | {max(x['peak_gb'] for x in res):.1f} |")
                continue
            out.append(f"| {ktok(n)} | {arm} | {sum(x['exact'] for x in res)}/{len(res)} | "
                       f"{mean([x.get('kl_first') for x in res]):.4f} | {pre:.1f} | {dense_pre / pre:.2f}x | "
                       f"{mean([x['decode_ms_per_token'] for x in res]):.2f} | "
                       f"{mean([x['decode_cache_len'] for x in res]):.0f} | {max(x['peak_gb'] for x in res):.1f} |")
    return "\n".join(out)


def main():
    for path in sys.argv[1:]:
        rep = json.load(open(path))
        mode = rep.get("mode") or ("scale" if rep.get("stage") == "B" else None)
        print(f"\n## {path} ({mode}, {rep['task']}, {len(rep['rows'])} prompts)\n")
        print({"stats": stats_tables, "outerr": outerr_table, "e2e": e2e_table, "scale": scale_table}[mode](rep))


if __name__ == "__main__":
    main()
