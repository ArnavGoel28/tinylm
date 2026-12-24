"""Build every chart and a summary table from results/runs.csv.

  python -m tinylm.report
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("results")
INK, ACCENT, SOFT, GOOD, BAD = "#1b1b1b", "#00a86b", "#9aa5a0", "#00a86b", "#d1495b"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "figure.dpi": 130, "savefig.bbox": "tight"})


def load(path: Path = OUT / "runs.csv") -> dict[str, dict]:
    """Latest successful row for each run name."""
    rows: dict[str, dict] = {}
    if not path.exists():
        return rows
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["status"] == "ok":
                for k in ("bpb", "val_loss", "tok_per_s", "peak_mem_mb", "params", "nonemb_params", "tokens",
                          "wall_s"):
                    r[k] = float(r[k]) if r.get(k) not in (None, "") else float("nan")
                rows[r["run"]] = r
    return rows


def noise(rows: dict, prefix: str) -> float | None:
    vals = [r["bpb"] for k, r in rows.items() if k.startswith(prefix)]
    return statistics.stdev(vals) if len(vals) >= 2 else None


def pick(rows: dict, set_name: str) -> list[tuple[str, dict]]:
    return [(k[len(set_name) + 1:], r) for k, r in rows.items() if r["set"] == set_name]


def chart_speed(rows, set_name="speed", file="speed_ladder.png", title="Speed ladder: each step keeps the ones before it"):
    items = pick(rows, set_name)
    if not items:
        return None
    names = [n for n, _ in items]
    tps = [r["tok_per_s"] / 1e3 for _, r in items]
    mem = [r["peak_mem_mb"] for _, r in items]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].barh(names, tps, color=[SOFT] * (len(names) - 1) + [ACCENT])
    for i, v in enumerate(tps):
        axes[0].text(v, i, f" {v:.0f}k ({v / tps[0]:.1f}x)", va="center")
    axes[0].set_xlabel("Training speed (thousand tokens per second)")
    axes[0].invert_yaxis()
    axes[1].barh(names, mem, color=SOFT)
    axes[1].set_xlabel("Peak GPU memory (MB)")
    axes[1].invert_yaxis()
    axes[1].set_yticklabels([])
    for i, (_, r) in enumerate(items):
        axes[1].text(r["peak_mem_mb"], i, f" BPB {r['bpb']:.4f}", va="center")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    return save(fig, file)


def chart_quality(rows):
    items = pick(rows, "quality")
    final = rows.get("ablate-final")
    if final:
        items.append(("q5-tuned-lr", final))
    if not items:
        return None
    sd = noise(rows, "seeds-baseline-")
    names = [n for n, _ in items]
    bpb = [r["bpb"] for _, r in items]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    prev = bpb[0]
    for i, v in enumerate(bpb):
        if i == 0:
            ax.bar(i, v, color=INK)
        else:
            d = v - prev
            ax.bar(i, abs(d), bottom=min(v, prev), color=GOOD if d < 0 else BAD)
            ax.text(i, max(v, prev), f"{d:+.4f}", ha="center", va="bottom")
            prev = v
    if sd:
        ax.axhspan(bpb[0] - 2 * sd, bpb[0] + 2 * sd, color=SOFT, alpha=0.25, lw=0)
        ax.text(len(bpb) - 0.5, bpb[0] + 2 * sd, " baseline ±2 sd (seed noise)", va="bottom", ha="right",
                color="#555")
    lo, hi = min(bpb), max(bpb)
    pad = max((hi - lo) * 0.6, 0.01)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xticks(range(len(names)), names, rotation=20, ha="right")
    ax.set_ylabel("Validation bits per byte (lower is better)")
    ax.set_title("Quality ladder at a fixed token budget", loc="left", fontweight="bold")
    return save(fig, "quality_waterfall.png")


def chart_ablate(rows):
    final = rows.get("ablate-final")
    items = [(n, r) for n, r in pick(rows, "ablate") if n != "final"]
    if not final or not items:
        return None
    sd = noise(rows, "seeds-final-")
    names = [n.replace("minus-", "without ") for n, _ in items]
    deltas = [r["bpb"] - final["bpb"] for _, r in items]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.barh(names, deltas, color=[BAD if d > 0 else GOOD for d in deltas])
    if sd:
        ax.axvspan(-2 * sd, 2 * sd, color=SOFT, alpha=0.3, lw=0)
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("Change in bits per byte when removed (positive means it was helping)")
    ax.invert_yaxis()
    ax.set_title("Ablations: remove one change from the final model", loc="left", fontweight="bold")
    return save(fig, "ablations.png")


def chart_lr(rows):
    items = sorted(((float(n.split("-", 1)[1]), r["bpb"]) for n, r in pick(rows, "lr") + pick(rows, "lr-wide")))
    if not items:
        return None
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot([a for a, _ in items], [b for _, b in items], "o-", color=ACCENT)
    ax.set_xscale("log")
    ax.set_xlabel("Peak learning rate")
    ax.set_ylabel("Validation bits per byte")
    ax.set_title("Learning-rate sweep", loc="left", fontweight="bold")
    return save(fig, "lr_sweep.png")


def chart_scaling(rows):
    items = pick(rows, "scaling")
    if not items:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    by_tokens: dict[float, list] = {}
    for _, r in items:
        by_tokens.setdefault(r["tokens"], []).append(r)
    colors = ["#9fd8c0", "#3fbf8f", ACCENT, "#006b44"]
    for i, (t, rs) in enumerate(sorted(by_tokens.items())):
        rs.sort(key=lambda r: r["nonemb_params"])
        axes[0].plot([r["nonemb_params"] for r in rs], [r["bpb"] for r in rs], "o-", color=colors[i % 4],
                     label=f"{t / 1e6:.0f}M tokens")
    for _, r in items:
        axes[1].scatter(6 * r["nonemb_params"] * r["tokens"], r["bpb"], color=ACCENT)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_ylabel("Validation bits per byte")
    axes[0].set_xlabel("Non-embedding parameters")
    axes[0].legend(frameon=False)
    axes[1].set_xlabel("Training compute, about 6 x params x tokens (FLOPs)")
    fig.suptitle("Scaling: quality against model size and compute", x=0.01, ha="left", fontweight="bold")
    return save(fig, "scaling.png")


def chart_tokenizer(rows):
    items = sorted(((int(n.split("-")[1]), r) for n, r in pick(rows, "tokenizer")))
    if not items:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    labels = [f"{v}" for v, _ in items]
    axes[0].bar(labels, [r["bpb"] for _, r in items], color=ACCENT)
    axes[0].set_ylabel("Validation bits per byte")
    lo = min(r["bpb"] for _, r in items)
    axes[0].set_ylim(lo * 0.97, max(r["bpb"] for _, r in items) * 1.01)
    axes[1].bar(labels, [r["tok_per_s"] / 1e3 for _, r in items], color=SOFT)
    axes[1].set_ylabel("Thousand tokens per second")
    for ax in axes:
        ax.set_xlabel("Vocabulary size")
    fig.suptitle("Tokenizer size: quality per byte and speed", x=0.01, ha="left", fontweight="bold")
    return save(fig, "tokenizer.png")


def chart_curves(rows):
    items = pick(rows, "quality")
    if not items:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i, (n, r) in enumerate(items):
        p = Path("runs") / r["run"] / "eval.csv"
        if not p.exists():
            continue
        with open(p, newline="") as f:
            ev = list(csv.DictReader(f))
        col = plt.cm.viridis(i / max(1, len(items) - 1))
        axes[0].plot([float(e["tokens"]) / 1e6 for e in ev], [float(e["bpb"]) for e in ev], color=col, label=n)
        axes[1].plot([float(e["elapsed_s"]) / 60 for e in ev], [float(e["bpb"]) for e in ev], color=col, label=n)
    axes[0].set_xlabel("Training tokens (millions)")
    axes[1].set_xlabel("Training time (minutes)")
    for ax in axes:
        ax.set_ylabel("Validation bits per byte")
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle("Learning curves by tokens and by wall-clock time", x=0.01, ha="left", fontweight="bold")
    return save(fig, "curves.png")


def save(fig, name: str) -> str:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    return name


def table(rows) -> str:
    lines = ["| Run | BPB | Val loss | k tok/s | Peak MB | Params | Minutes |", "|---|---|---|---|---|---|---|"]
    for k, r in rows.items():
        lines.append(f"| {k} | {r['bpb']:.4f} | {r['val_loss']:.4f} | {r['tok_per_s'] / 1e3:.1f} | "
                     f"{r['peak_mem_mb']:.0f} | {r['params'] / 1e6:.2f}M | {r['wall_s'] / 60:.1f} |")
    return "\n".join(lines)


def main() -> None:
    rows = load()
    if not rows:
        raise SystemExit("No finished runs in results/runs.csv yet")
    made = [c for c in (chart_speed(rows),
                        chart_speed(rows, "speed-final", "speed_final.png",
                                    "Final model: simple vs fast kernels (same maths)"),
                        chart_quality(rows), chart_ablate(rows), chart_lr(rows),
                        chart_scaling(rows), chart_tokenizer(rows), chart_curves(rows)) if c]
    notes = []
    for prefix, label in (("seeds-baseline-", "baseline"), ("seeds-final-", "final")):
        sd = noise(rows, prefix)
        if sd is not None:
            notes.append(f"- Seed standard deviation ({label}): {sd:.4f} BPB. Differences under {2 * sd:.4f} "
                         "are treated as no clear effect.")
    md = "# Results\n\nGenerated from `runs.csv` by `python -m tinylm.report`.\n\n" + "\n".join(notes) + \
         "\n\n" + "\n".join(f"![{c}]({c})" for c in made) + "\n\n## All runs\n\n" + table(rows) + "\n"
    (OUT / "RESULTS.md").write_text(md)
    print(f"Wrote {len(made)} charts and results/RESULTS.md")
    print(json.dumps({"charts": made}))


if __name__ == "__main__":
    main()
