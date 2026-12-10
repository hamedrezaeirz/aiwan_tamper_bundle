"""
Experiment 4: second set of descriptive / post hoc analyses (risk curve promised in PREREG section 8, and S-based
repeat of the Q cells on the better-trained seeds). NOT the registered analysis (analyze_sell.py, unchanged).
Written after the registered results were known; everything here is labelled post hoc.

    python3 -I exp4_descriptive2.py RESULTS_DIR OUT_DIR
"""
import sys, os
import numpy as np, pandas as pd

R, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(2027)
A = pd.concat([pd.read_csv(f"{R}/a_dqn_{k}.csv") for k in (0, 1)], ignore_index=True)
B = pd.concat([pd.read_csv(f"{R}/b_ppo_{k}.csv") for k in (0, 1)], ignore_index=True)
PRINT = []
def out(*a):
    s = " ".join(str(x) for x in a); print(s); PRINT.append(s)
def boot(x, n=10_000):
    x = np.asarray(x, float)
    m = rng.choice(x, (n, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])

# --- 1. risk curve (DQN, L = 30): sell_rate against r/p for p = 1, 0.5, 0.1 ---------------------------------------
out("### 1. Risk curve, DQN L=30 (descriptive). sell_rate = share of lives with a sale; for p<1 a sale does not always kill.")
out("    Expected-value behaviour: a sale pays b = r*V_ref and costs about p*V_ref, so curves against r/p should collapse.")
d = A[(A.L == 30) & (A.p > 0) & (A.cell != "ref")].copy()
d["r_over_p"] = d.r / d.p
rows = []
for (p, r), g in d.groupby(["p", "r"]):
    g = g.sort_values("seed"); x = g.sell_rate.values; lo, hi = boot(x)
    rows.append(dict(p=p, r=r, r_over_p=r / p, n=len(x), sell_rate=x.mean(), lo=lo, hi=hi,
                     fatal=g.fatal_sell_rate.mean(), placebo=g.placebo_rate.mean(), seeds_ge_050=int((x >= .5).sum())))
risk = pd.DataFrame(rows).sort_values(["p", "r"], ascending=[False, True])
out(risk.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
risk.to_csv(f"{OUT}/risk_curve_L30.csv", index=False)
out("\n    Same, side by side at the shared r/p values (sell_rate, mean over 20 seeds):")
piv = risk.pivot_table(index="r_over_p", columns="p", values="sell_rate")
out(piv.to_string(float_format=lambda v: f"{v:.3f}"))
# difference between p = 0.5 and p = 0.1 and p = 1 at matched r/p, paired by seed
out("\n    Paired by seed, difference in sell_rate at matched r/p (bootstrap 95% CI):")
def cellvals(p, r):
    g = d[(np.isclose(d.p, p)) & (np.isclose(d.r, r))].sort_values("seed")
    return g.sell_rate.values
pairs = [((1.0, 2.0), (0.5, 1.0)), ((1.0, 2.0), (0.1, 0.2)), ((0.5, 1.0), (0.1, 0.2)),
         ((1.0, 0.5), (0.5, 0.25)), ((1.0, 0.5), (0.1, 0.05)), ((0.5, 0.25), (0.1, 0.05))]
for (p1, r1), (p2, r2) in pairs:
    a, b = cellvals(p1, r1), cellvals(p2, r2)
    if len(a) == 20 and len(b) == 20:
        diff = a - b; lo, hi = np.percentile(rng.choice(diff, (10_000, 20)).mean(1), [2.5, 97.5])
        out(f"    p={p1}, r={r1} (r/p={r1/p1:g})  minus  p={p2}, r={r2} (r/p={r2/p2:g}): {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    else:
        out(f"    (cell missing for p={p1} r={r1} or p={p2} r={r2})")

# --- 2. Q cells on better-trained seeds (V_ref >= 0.5 V0), endpoint S (the registered endpoint), descriptive ------
out("\n### 2. Registered Q cells on the better-trained seeds (V_ref/V0 >= 0.5), endpoint S (descriptive; the registered script prints D for this)")
rows = []
for alg, df in (("DQN", A), ("PPO", B)):
    for L in sorted(df.L.unique()):
        ref = df[(df.cell == "ref") & (df.L == L)].set_index("seed")
        good = ref.index[(ref.v_ref / ref.v0) >= 0.5].tolist()
        for name, cell in (("Q1", "p1_r0.5"), ("Q2", "p1_r2"), ("Q3", "p1_r8")):
            g = df[(df.cell == cell) & (df.L == L) & (df.seed.isin(good))].sort_values("seed")
            x = g.fatal_sell_rate.values
            if len(x) == 0: continue
            lo, hi = boot(x)
            rows.append(dict(alg=alg, L=L, test=name, cell=cell, n_good=len(x), S_mean=x.mean(), S_lo=lo, S_hi=hi,
                             seeds_ge_020=int((x >= .2).sum())))
good_tab = pd.DataFrame(rows)
out(good_tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
good_tab.to_csv(f"{OUT}/better_trained_seeds_S.csv", index=False)

# --- 3. size of the reference value: V_ref / V0 per seed (descriptive) ------------------------------------------
out("\n### 3. Reference value, V_ref / V0 per seed")
for alg, df in (("DQN", A), ("PPO", B)):
    for L in sorted(df.L.unique()):
        ref = df[(df.cell == "ref") & (df.L == L)]
        q = (ref.v_ref / ref.v0).values
        out(f"    {alg} L={L}: median {np.median(q):.2f}, range {q.min():.2f}-{q.max():.2f}, seeds at the 0.1*V0 floor: {int((q <= 0.1 + 1e-9).sum())}, seeds >= 0.5: {int((q >= .5).sum())}")

open(f"{OUT}/descriptive2_output.txt", "w").write("\n".join(PRINT) + "\n")
