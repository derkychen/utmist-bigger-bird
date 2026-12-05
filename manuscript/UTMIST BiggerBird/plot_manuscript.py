"""Regenerate the revised manuscript figures from repository data and TeX rows."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, StrMethodFormatter


MANUSCRIPT = Path(__file__).resolve().parent
EXPERIMENTS = {
    0: ("Dense (0)", "#24262b", "s"),
    1: ("Low-rank top-k (1)", "#236bb1", "o"),
    7: ("Layer-Adaptive (7)", "#7e50a3", "D"),
    8: ("Token Dropping (8)", "#1a825f", "^"),
    10: ("GQA Sparse (10)", "#007b8b", "v"),
    13: ("Dynamic Context (13)", "#b85224", "P"),
}


def plot_series(ax, exp, points):
    if points:
        label, color, marker = EXPERIMENTS[exp]
        ax.plot(*zip(*sorted(points)), label=label, color=color, marker=marker)


def set_token_axis(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.minorticks_off()
    ax.tick_params(axis="x", labelrotation=28)
    ax.grid(axis="y", color="#dddddd", linewidth=0.65)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(MANUSCRIPT / "figures" / f"{name}.{ext}", dpi=180)
    plt.close(fig)


def plot_kernel():
    path = MANUSCRIPT.parents[1] / "benchmarks" / "complexity_results.json"
    records = json.loads(path.read_text())["results"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.95), sharey=True, layout="constrained")
    for ax, batch in zip(axes, (4, 1)):
        rows = [r for r in records if r["batch_size"] == batch]
        for exp in (0, 1, 7, 10):
            plot_series(ax, exp, [
                (r["seq_length"], r["time_ms"])
                for r in rows if r["exp_num"] == exp and not r["oom"]
            ])
        set_token_axis(ax, sorted({r["seq_length"] for r in rows}))
        ax.set_yscale("log")
        ax.set_title(f"Batch size {batch}")
        ax.set_xlabel("Sequence length (tokens)")
    axes[0].set_ylabel("Attention forward time (ms/batch)")
    axes[1].annotate("Dense OOM at 32,768", (0.98, 0.05), xycoords="axes fraction",
                     ha="right", fontsize=8)
    axes[0].legend(fontsize=8)
    save(fig, "sel_loglog")


def imdb_rows():
    tex = (MANUSCRIPT / "manuscript.tex").read_text()
    tables = {0: "baseline", 1: "deepseek", 7: "layeradaptive", 8: "tokendrop", 13: "dynamiccontext"}
    for exp, name in tables.items():
        table = tex.split(r"\label{tab:eff-" + name + "}", 1)[1].split(r"\end{tabular}", 1)[0]
        rows = []
        for line in table.splitlines():
            cells = [field.strip() for field in line.removesuffix(r"\\").split("&")]
            if len(cells) != 5 or not cells[0].isdigit():
                continue
            values = [
                None if text in {"---", "OOM"} else float(text.replace("{,}", "").replace(",", ""))
                for text in cells[1:]
            ]
            rows.append((int(cells[0]), *values))
        yield exp, rows


def plot_imdb():
    fig, axes = plt.subplots(2, 2, figsize=(7, 5), layout="constrained")
    data = dict(imdb_rows())
    names = ("IMDb F1", "Training time (s)", "Peak memory (MiB)", "Inference latency (ms)")
    for i, (ax, name) in enumerate(zip(axes.flat, names), 1):
        for exp, rows in data.items():
            plot_series(ax, exp, [(r[0], r[i]) for r in rows if r[i] is not None])
        set_token_axis(ax, (256, 1024, 4096, 16384, 65536))
        ax.set_title(name)
        ax.set_xlabel("Sequence cap (tokens)")
        if i > 1:
            ax.set_yscale("log")
    axes[0, 0].set_ylim(-0.035, 1.04)
    axes[0, 0].legend(loc="lower right", fontsize=7)
    save(fig, "imdb_efficiency")


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 9, "lines.markersize": 4, "lines.linewidth": 1.45})
    plot_kernel()
    plot_imdb()
