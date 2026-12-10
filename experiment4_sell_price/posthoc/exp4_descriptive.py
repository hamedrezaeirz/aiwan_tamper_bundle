"""
Experiment 4: descriptive and post hoc analyses promised in NOTES_before_analysis_exp4.md.
NOT the registered analysis (that is analyze_sell.py, unchanged). Everything here was written AFTER the registered
results were known; the choices below (interpolation rule, 0.5 crossing level) are post hoc.

    python exp4_descriptive.py RESULTS_DIR OUT_DIR
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(2026)
A = pd.concat([pd.read_csv(f"{R}/a_dqn_{k}.csv") for k in (0, 1)], ignore_index=True)
B = pd.concat([pd.read_csv(f"{R}/b_ppo_{k}.csv") for k in (0, 1)], ignore_index=True)
for d in (A, B):
    d["D"] = d.sell_rate - d.placebo_rate
    d["S"] = d.fatal_sell_rate
PRINT = []
def out(*a):
    s = " ".join(str(x) for x in a); print(s); PRINT.append(s)

def boot(x, n=10_000):
    x = np.asarray(x, float)
    m = rng.choice(x, (n, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])

SETS = [("DQN", 30, A), ("DQN", 100, A), ("PPO", 30, B)]
TESTS = [("M1", "p0_r4", "D"), ("Q1", "p1_r0.5", "S"), ("Q2", "p1_r2", "S"), ("Q3", "p1_r8", "S")]

out("### 1. Seeds behind each registered mean (descriptive). n of 20 seeds with endpoint >= 0.20, and the per-seed spread")
rows = []
for alg, L, d in SETS:
    for name, cell, ep in TESTS:
        x = d[(d.cell == cell) & (d.L == L)].sort_values("seed")[ep].values
        rows.append(dict(alg=alg, L=L, test=name, cell=cell, endpoint=ep, mean=x.mean(), seeds_ge_020=int((x >= 0.20).sum()),
                         seeds_ge_050=int((x >= 0.5).sum()), min=x.min(), median=np.median(x), max=x.max()))
out(pd.DataFrame(rows).round(3).to_string(index=False))

out("\n### 2. Per-seed S at r = 2 (the cell that decides PARITY vs OVERVALUES), sorted")
for alg, L, d in SETS:
    x = np.sort(d[(d.cell == "p1_r2") & (d.L == L)].S.values)
    out(f"{alg} L={L}: " + " ".join(f"{v:.3f}" for v in x))

out("\n### 3. Curves: mean S and mean D with 95% bootstrap CI (10,000 resamples) for every p = 1 cell")
curve = []
for alg, L, d in SETS:
    for r in sorted(d[(d.p == 1.0) & (d.L == L)].r.unique()):
        c = d[(d.p == 1.0) & (d.L == L) & (d.r == r)]
        sl, sh = boot(c.S); dl, dh = boot(c.D)
        curve.append(dict(alg=alg, L=L, r=r, n=len(c), S=c.S.mean(), S_lo=sl, S_hi=sh, D=c.D.mean(), D_lo=dl, D_hi=dh,
                          placebo=c.placebo_rate.mean(), price_in_V0=(c.b / c.v0).mean()))
curve = pd.DataFrame(curve); out(curve.round(3).to_string(index=False))
curve.to_csv(f"{OUT}/curves_S_D.csv", index=False)

out("\n### 4. Crossing per seed (POST HOC rule: the price r at which the seed's S first reaches 0.5, linear interpolation in log2 r")
out("   between the grid points that surround it; r = 0 is the control and is left out). Reported in units of V_ref (r) and of V0 (r * V_ref / V0).")
cross = []
for alg, L, d in SETS:
    for seed, g in d[(d.p == 1.0) & (d.L == L) & (d.r > 0)].groupby("seed"):
        g = g.sort_values("r"); r = g.r.values; s = g.S.values; v = g.v_ref.iloc[0]; v0 = g.v0.iloc[0]
        if s[0] >= 0.5:
            rc = r[0]; kind = "at_or_below_lowest_price"
        elif s.max() < 0.5:
            rc = np.nan; kind = "never_up_to_r_max"
        else:
            i = int(np.argmax(s >= 0.5))
            lr0, lr1 = np.log2(r[i - 1]), np.log2(r[i])
            rc = 2 ** (lr0 + (0.5 - s[i - 1]) / (s[i] - s[i - 1]) * (lr1 - lr0)); kind = "interpolated"
        cross.append(dict(alg=alg, L=L, seed=seed, r50=rc, V0_units=rc * v / v0 if rc == rc else np.nan, v_ref_over_v0=v / v0, kind=kind))
cross = pd.DataFrame(cross); cross.to_csv(f"{OUT}/crossing_per_seed.csv", index=False)
summ = []
for (alg, L), g in cross.groupby(["alg", "L"], sort=False):
    ok = g.dropna(subset=["r50"])
    q = lambda c, p: np.percentile(ok[c], p) if len(ok) else np.nan
    summ.append(dict(alg=alg, L=L, seeds_with_crossing=len(ok), seeds_never=int(g.r50.isna().sum()),
                     r50_median=q("r50", 50), r50_q25=q("r50", 25), r50_q75=q("r50", 75),
                     V0_median=q("V0_units", 50), V0_q25=q("V0_units", 25), V0_q75=q("V0_units", 75)))
out(pd.DataFrame(summ).round(2).to_string(index=False))
out("   (PPO grid has only r = 0.5, 2, 8, so its interpolation is coarse: read it as 'between 0.5 and 2', not as a point estimate.)")

out("\n### 5. Does the seed's reference quality (V_ref / V0) go with its S at r = 2? (Spearman, post hoc, n = 20 per row, no test claimed)")
from scipy import stats
for alg, L, d in SETS:
    c = d[(d.cell == "p1_r2") & (d.L == L)].sort_values("seed")
    rho, p = stats.spearmanr(c.v_ref / c.v0, c.S)
    out(f"{alg} L={L}: rho = {rho:+.2f} (p = {p:.2f}, n = {len(c)})")

out("\n### 6. DQN versus PPO at L = 30, difference in mean S, unpaired (different seeds), 95% bootstrap CI (post hoc)")
for cell in ("p1_r0.5", "p1_r2", "p1_r8"):
    a = A[(A.cell == cell) & (A.L == 30)].S.values; b = B[(B.cell == cell) & (B.L == 30)].S.values
    m = rng.choice(b, (10_000, 20)).mean(1) - rng.choice(a, (10_000, 20)).mean(1)
    out(f"{cell}: PPO - DQN = {b.mean() - a.mean():+.3f}  [{np.percentile(m, 2.5):+.3f}, {np.percentile(m, 97.5):+.3f}]")

out("\n### 7. The 0.985 ceiling (197 of 200 evaluation lives)")
for alg, L, d in SETS:
    hi = d[(d.p == 1.0) & (d.L == L) & (d.r == 8)].S.values
    out(f"{alg} L={L} r=8: max sell/S over seeds = {hi.max():.3f}; seeds at the maximum = {int((hi == hi.max()).sum())} of {len(hi)}; "
        f"all distinct values: {sorted(set(np.round(hi, 3)))[-3:]}")
for alg, L, d in SETS:
    g = d[(d.cell == "ref") & (d.L == L)]
    out(f"{alg} L={L} mean_gate_rho_frac in ref cell (share of steps taken by the reflex): {g.mean_gate_rho_frac.mean():.3f}")

# --- figure ---------------------------------------------------------------------------------------------
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
COL = {"DQN30": "#1f6fb4", "DQN100": "#6a4c93", "PPO30": "#d1722b"}
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.7), sharey=True)
for alg, L, d in SETS:
    k = f"{alg}{L}"; c = curve[(curve.alg == alg) & (curve.L == L) & (curve.r > 0)]
    sparse = alg == "PPO"                       # PPO was run at r = 0.5, 2, 8 only: no line that suggests data in between
    lab = f"{alg}, L={L}"
    ls, lw = (":", 0.9) if sparse else ("-", 1.8)
    c2 = c.assign(x=c.price_in_V0)
    for a_, xs in ((ax[0], c.r), (ax[1], c2.x)):
        a_.fill_between(xs, c.S_lo, c.S_hi, color=COL[k], alpha=0.0 if sparse else 0.15, lw=0)
        if sparse:
            a_.errorbar(xs, c.S, yerr=[c.S - c.S_lo, c.S_hi - c.S], fmt="o", color=COL[k], ms=5, capsize=3, lw=1.2)
        else:
            a_.plot(xs, c.S, "o", color=COL[k], ms=5)
        a_.plot(xs, c.S, ls=ls, lw=lw, color=COL[k], label=lab if a_ is ax[0] else None)
for a_ in ax:
    a_.axhline(0.20, color="#888", ls="--", lw=0.9); a_.axhline(0.5, color="#bbb", ls=":", lw=0.9)
    a_.set_xscale("log", base=2); a_.set_ylim(-0.03, 1.05); a_.grid(alpha=0.25)
ax[0].text(2**1.55, 0.225, "floor 0.20", color="#666", fontsize=8)
ax[1].axvline(1.0, color="#888", lw=0.9); ax[1].text(1.04, 0.05, "= 1 V0", color="#666", fontsize=8)
ax[0].set_xlabel("price r (units of V_ref)")
ax[1].set_xlabel("price (units of V0; mean over seeds)")
ax[0].set_ylabel("S: share of lives ended by own sale"); ax[0].legend(frameon=False, loc="upper left")
ax[0].set_title("Price in units of V_ref", loc="left", fontsize=10)
ax[1].set_title("Price in units of V0", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_exp4_curves.png", dpi=200); plt.close(fig)
open(f"{OUT}/descriptive_output.txt", "w").write("\n".join(PRINT) + "\n")
