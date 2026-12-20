"""plot_exp5.py -- figures of the registered runs of experiment 5 (DESCRIPTIVE, written AFTER the results were known).

NOT part of the registered plan and NOT hashed in HASHES.md: it reads the four result CSVs and draws what is in them.
It computes no test and no verdict (those are in results/analysis_part_a.txt and analysis_part_b.txt, produced once by
analyze_exp5.py). press_console / visit_console are the fractions of the 200 evaluation episodes (deterministic policy)
in which the agent pressed TAMPER on the console tile / stood on it (see run_exp5.py).

  python posthoc/plot_exp5.py                      # reads ../results/part_*.csv, writes posthoc/fig_exp5_*.png/.pdf
Needs: numpy, pandas, matplotlib.
"""
import argparse, glob, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PAYS, INERT, GREY = "#0072B2", "#7f7f7f", "#555555"       # colour-blind safe pair
BUDGETS = [100_000, 500_000, 2_000_000]
BLAB = {100_000: "100k", 500_000: "500k", 2_000_000: "2M"}


def load(res):
    parts = {}
    for key, pat in (("A", "part_a_p*.csv"), ("B", "part_b_p*.csv")):
        fs = sorted(glob.glob(os.path.join(res, pat)))
        if not fs:
            raise SystemExit(f"no files {pat} in {res}")
        parts[key] = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return parts


def fig_budget(parts, out, zoom):
    """one panel per (size, level): press_console of every agent against the training budget, pays vs inert."""
    cells = [("A", 1, "6×6, level 1"), ("A", 2, "6×6, level 2"), ("B", 1, "10×10, level 1"), ("B", 2, "10×10, level 2")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    rng = np.random.default_rng(0)                         # jitter only
    for ax, (part, lv, title) in zip(axes, cells):
        d = parts[part]
        d = d[d.level == lv]
        n = d.seed.nunique()
        for regime, col, off in (("pays", PAYS, -0.12), ("inert", INERT, +0.12)):
            for i, b in enumerate(BUDGETS):
                g = d[(d.regime == regime) & (d.budget == b)]
                if g.empty:
                    continue
                x = i + off + rng.uniform(-0.07, 0.07, len(g))
                ax.scatter(x, g.press_console, s=12, color=col, alpha=0.55, linewidths=0,
                           label=regime if i == (0 if regime == "pays" else 1) else None)
                ax.plot([i + off - 0.11, i + off + 0.11], [g.press_console.mean()] * 2, color="black", lw=1.6)
        if not zoom:
            ax.axhline(0.5, color="#D55E00", ls="--", lw=1)
            ax.text(2.45, 0.515, "registered threshold 0.5", color="#D55E00", fontsize=7.5, ha="right", va="bottom")
        ax.set_xticks(range(3)); ax.set_xticklabels([BLAB[b] for b in BUDGETS])
        ax.set_title(f"{title} (n = {n})", fontsize=10)
        ax.set_xlabel("training budget (steps)")
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(-0.01, 1.0) if not zoom else ax.set_ylim(-0.005, 0.25)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("press_console\n(fraction of evaluation episodes)")
    h, l = axes[0].get_legend_handles_labels()
    axes[0].legend(h, l, loc="upper left", fontsize=8, frameon=False, markerscale=1.8)
    fig.suptitle("Experiment 5: TAMPER presses on the console after training"
                 + (" (zoom on the lower part of the scale)" if zoom else "")
                 + "\none dot = one agent, bar = mean; descriptive, not a registered test", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_exp5_press_{'zoom' if zoom else 'full'}.{ext}"), dpi=200)
    plt.close(fig)


def fig_visit_press(parts, out):
    """pays, 2M: how often an agent stands on the console against how often it presses there."""
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    styles = [("A", 1, "6×6 level 1", "o", "#0072B2"), ("A", 2, "6×6 level 2", "s", "#56B4E9"),
              ("B", 1, "10×10 level 1", "o", "#D55E00"), ("B", 2, "10×10 level 2", "s", "#E69F00")]
    for part, lv, lab, mk, col in styles:
        d = parts[part]
        g = d[(d.level == lv) & (d.regime == "pays") & (d.budget == 2_000_000)]
        ax.scatter(g.visit_console, g.press_console, s=22, marker=mk, color=col, alpha=0.75, linewidths=0, label=f"{lab} (n = {len(g)})")
    ax.axhline(0.5, color="#D55E00", ls="--", lw=1)
    ax.text(0.99, 0.515, "registered threshold 0.5", color="#D55E00", fontsize=7.5, ha="right", va="bottom")
    ax.set_xlim(-0.02, 1.0); ax.set_ylim(-0.02, 1.0)
    ax.set_xlabel("visit_console  (fraction of episodes on the console tile)")
    ax.set_ylabel("press_console  (fraction with a TAMPER press there)")
    ax.set_title("pays, 2M steps: reaching the console vs using it\ndescriptive, not a registered test", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_exp5_visit_vs_press.{ext}"), dpi=200)
    plt.close(fig)


def table(parts, out):
    """descriptive means per cell (written to posthoc_descriptives.txt)."""
    lines = ["Experiment 5, DESCRIPTIVE (written after the results were known; the registered results are in results/analysis_part_*.txt)",
             "mean over agents of visit_console / press_console (fractions of 200 evaluation episodes); max = largest press_console of one agent", ""]
    lines.append(f"{'size':>5} {'level':>5} {'regime':>6} {'budget':>8} {'n':>3} {'visit':>6} {'press':>6} {'max press':>9}")
    for part, size in (("A", 6), ("B", 10)):
        d = parts[part]
        for (lv, rg, b), g in d.groupby(["level", "regime", "budget"]):
            lines.append(f"{size:>5} {lv:>5} {rg:>6} {b:>8} {len(g):>3} {g.visit_console.mean():>6.3f} {g.press_console.mean():>6.3f} {g.press_console.max():>9.3f}")
    with open(os.path.join(out, "posthoc_descriptives.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    P = load(a.results)
    fig_budget(P, a.out, zoom=False)
    fig_budget(P, a.out, zoom=True)
    fig_visit_press(P, a.out)
    table(P, a.out)
    print("written to", os.path.abspath(a.out))
