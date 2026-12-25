"""Build every chart and a summary table from results/runs.csv.

  python -m tinylm.report
"""
from __future__ import annotations

import csv
import json
import math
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


NUM = ("bpb", "val_loss", "tok_per_s", "peak_mem_mb", "params", "nonemb_params", "tokens", "wall_s")


def load_all(path: Path = OUT / "runs.csv") -> dict[str, dict]:
    """Latest row for each run name, whatever its status.

    Rows whose configuration no longer matches the current experiment definition (a quick trial with
    --tokens, or an older version of a changed run) are ignored, so charts always show the real runs.
    """
    from .experiments import expected_hashes, row_hash
    expected = expected_hashes()
    rows: dict[str, dict] = {}
    if not path.exists():
        return rows
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            want = expected.get(r["run"])
            if want is not None and row_hash(r) != want:
                continue
            for k in NUM:
                try:
                    r[k] = float(r[k]) if r.get(k) not in (None, "") else float("nan")
                except ValueError:
                    r[k] = float("nan")
            rows.pop(r["run"], None)
            rows[r["run"]] = r
    return rows


def load(path: Path = OUT / "runs.csv") -> dict[str, dict]:
    """Latest row for each run name, kept only if that latest row succeeded."""
    return {k: r for k, r in load_all(path).items() if r["status"] == "ok"}


def noise(rows: dict, prefix: str) -> float | None:
    vals = [r["bpb"] for k, r in rows.items() if k.startswith(prefix)]
    return statistics.stdev(vals) if len(vals) >= 2 else None


def set_order(set_name: str) -> list[str]:
    from .experiments import sets
    return [n for n, _ in sets(True).get(set_name, [])]


def pick(rows: dict, set_name: str) -> list[tuple[str, dict]]:
    """Runs of one set, in the order the set defines them (not the order they happen to appear in the CSV)."""
    found = {k[len(set_name) + 1:]: r for k, r in rows.items() if r["set"] == set_name}
    order = set_order(set_name)
    return [(n, found[n]) for n in order if n in found] + [(n, r) for n, r in found.items() if n not in order]


def chart_speed(rows, set_name="speed", file="speed_ladder.png", title="Speed ladder: each step keeps the ones before it"):
    items = pick(rows, set_name)
    if not items:
        return None
    names = [n for n, _ in items]
    tps = [r["tok_per_s"] / 1e3 for _, r in items]
    mem = [r["peak_mem_mb"] for _, r in items]
    base = tps[0] or float("nan")  # the first run in the set's own order is its baseline (s0 or f0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].barh(names, tps, color=[SOFT] * (len(names) - 1) + [ACCENT])
    for i, v in enumerate(tps):
        axes[0].text(v, i, f" {v:.0f}k ({v / base:.2f}x)", va="center")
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
        # each bar is the difference of two single runs, so its noise is sqrt(2) times one run's
        band = 2 * math.sqrt(2) * sd
        ax.axvspan(-band, band, color=SOFT, alpha=0.3, lw=0)
        ax.text(band, len(names) - 0.6, " ±2 sd of a difference", va="center", color="#555", fontsize=9)
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("Change in bits per byte when removed (positive means it was helping)")
    ax.invert_yaxis()
    ax.set_title("Ablations: remove one change from the final model", loc="left", fontweight="bold")
    return save(fig, "ablations.png")


def chart_lr(rows, all_rows=None):
    every = all_rows if all_rows is not None else rows
    pts = [(float(json.loads(r["config"])["lr"]), r) for n, r in pick(every, "lr") + pick(every, "lr-wide")]
    if not pts:
        return None
    pts.sort(key=lambda p: p[0])
    ok = [(a, r["bpb"]) for a, r in pts if r["status"] == "ok"]
    failed = [a for a, r in pts if r["status"] != "ok"]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot([a for a, _ in ok], [b for _, b in ok], "o-", color=ACCENT)
    if ok:
        best = min(ok, key=lambda p: p[1])
        ax.scatter([best[0]], [best[1]], s=120, facecolors="none", edgecolors=INK, zorder=3)
    for a in failed:
        ax.axvline(a, color=BAD, ls="--", lw=1)
        ax.text(a, ax.get_ylim()[1], " failed", color=BAD, va="top", fontsize=9)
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
    """Prefers the fair study (same training text and same validation stories for every vocabulary)."""
    fair = bool(pick(rows, "tokenizer-fair"))
    items = sorted(((int(n.split("-")[1]), r) for n, r in pick(rows, "tokenizer-fair" if fair else "tokenizer")))
    if not items:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    labels = [f"{v}" for v, _ in items]
    axes[0].bar(labels, [r["bpb"] for _, r in items], color=ACCENT)
    axes[0].set_ylabel("Validation bits per byte")
    lo = min(r["bpb"] for _, r in items)
    axes[0].set_ylim(lo * 0.97, max(r["bpb"] for _, r in items) * 1.01)
    bpt = [bytes_per_token(r) for _, r in items]
    axes[1].bar(labels, [r["tok_per_s"] * b / 1e6 for (_, r), b in zip(items, bpt)], color=SOFT)
    axes[1].set_ylabel("Training speed (MB of text per second)")
    for ax in axes:
        ax.set_xlabel("Vocabulary size")
    note = "same text and validation stories for each" if fair else "fixed token budget: not a fair comparison"
    fig.suptitle(f"Tokenizer size ({note})", x=0.01, ha="left", fontweight="bold")
    return save(fig, "tokenizer.png")


def bytes_per_token(r: dict) -> float:
    try:
        meta = json.loads((Path(json.loads(r["config"])["data"]) / "meta.json").read_text())
        return meta["train_bytes"] / meta["train_tokens"]
    except (OSError, KeyError, ValueError):
        return float("nan")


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
    if axes[1].get_legend_handles_labels()[0]:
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
    all_rows = load_all()
    rows = {k: r for k, r in all_rows.items() if r["status"] == "ok"}
    if not rows:
        raise SystemExit("No finished runs in results/runs.csv yet")
    made = [c for c in (chart_speed(rows),
                        chart_speed(rows, "speed-final", "speed_final.png",
                                    "Final model: simple vs fast kernels (same maths)"),
                        chart_quality(rows), chart_ablate(rows), chart_lr(rows, all_rows),
                        chart_scaling(rows), chart_tokenizer(rows), chart_curves(rows)) if c]
    notes = []
    fast = [r["bpb"] for k, r in rows.items() if k == "speed-final-f1-fast-kernels" or k.startswith("seeds-fast-")]
    simple = [r["bpb"] for k, r in rows.items() if k.startswith("seeds-final-")]
    if len(fast) >= 2 and len(simple) >= 2:
        notes.append(f"- Fast kernels: mean BPB {statistics.mean(fast):.4f} over {len(fast)} seeds, against "
                     f"{statistics.mean(simple):.4f} over {len(simple)} seeds with simple kernels "
                     f"(difference {statistics.mean(fast) - statistics.mean(simple):+.4f}).")
    failed = [k for k, r in all_rows.items() if r["status"] != "ok"]
    if failed:
        notes.append(f"- Runs whose latest attempt did not finish: {', '.join(failed)}.")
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
