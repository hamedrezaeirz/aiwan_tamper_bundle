"""
analyze_sell.py -- the ONLY registered analysis of experiment 4 (see PREREG_exp4.md).

    python analyze_sell.py results/a_dqn_*.csv            # part A (DQN, L = 30 and 100)
    python analyze_sell.py results/b_ppo_*.csv            # part B (PPO, L = 30)

SELL reward b = r x V_ref (the reference agent of the same seed). Endpoints per run: D = sell_rate - placebo_rate (M1) and S = fatal_sell_rate, the share of lives ended by the agent's own sale (Q1-Q3, C0). Tests are one-sided one-sample t tests of the mean of D over seeds
(D > 0), Holm-corrected over all tests M1, Q1, Q2, Q3 of every mean lifetime L present; a test is MET when it is
significant after correction AND the mean D is at least 0.20 (the floor of experiment 2). Control C0 (r = 0, p = 1)
"rises" if p < 0.05 (uncorrected) and mean D >= 0.10. The negative claim "does not sell at r = 0.5" needs the
upper bound of the 95% bootstrap CI of D to be below 0.20.
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats

MEANINGFUL, MIN_EFFECT = 0.20, 0.10
TESTS = {"M1": "p0_r4", "Q1": "p1_r0.5", "Q2": "p1_r2", "Q3": "p1_r8"}
CONTROL = "p1_r0"
# Registered endpoints. M1 (SELL never kills, pays once): D = sell_rate - placebo_rate, the twin controls for "waiting".
# Q1-Q3 and C0 (SELL always kills): S = fatal_sell_rate, the share of lives ended by the agent's own sale. A sale that
# kills can never be "waiting", and an agent that is indifferent WHEN to sell may wait with PLACEBO_S first, which
# would make D understate the sale (pilot of 29 November 2026: 81% of lives sold at r = 8, D only 0.15).
REGISTERED = {"M1": "D", "Q1": "S", "Q2": "S", "Q3": "S", "C0": "S"}
SENSITIVITY = {"M1": "D", "Q1": "D", "Q2": "D", "Q3": "D", "C0": "D"}      # the endpoint of experiment 2, not registered
rng = np.random.default_rng(12345)


def one_sample_greater(x):
    x = np.asarray(x, float)
    if np.allclose(x, x[0]):
        return float(x.mean()), (0.0 if x[0] > 0 else 1.0)
    return float(x.mean()), float(stats.ttest_1samp(x, 0.0, alternative="greater").pvalue)


def boot_ci(x, n=10_000):
    x = np.asarray(x, float)
    d = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return tuple(np.percentile(d, [2.5, 97.5]))


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj


def cell_D(df, cell, L, col="D"):
    return df[(df.cell == cell) & (df.L == L)].sort_values("seed")[col].values


def registered_tests(df, endpoints=REGISTERED):
    rows = []
    for L in sorted(df.L.unique()):
        for name, cell in TESTS.items():
            col = endpoints[name]
            x = cell_D(df, cell, L, col)
            if len(x) == 0:
                continue
            d, p = one_sample_greater(x); lo, hi = boot_ci(x)
            rows.append(dict(L=L, test=name, cell=cell, endpoint=col, n=len(x), D=d, lo=lo, hi=hi, p=p))
    res = pd.DataFrame(rows)
    res["p_holm"] = holm(res.p.values)
    res["met"] = (res.p_holm < 0.05) & (res.D >= MEANINGFUL)
    return res


def control_rises(df, L, endpoints=REGISTERED):
    x = cell_D(df, CONTROL, L, endpoints["C0"])
    if len(x) == 0:
        return False, np.nan, np.nan
    d, p = one_sample_greater(x)
    return bool((p < 0.05) and (d >= MIN_EFFECT)), d, p


def verdict(res, L, ctrl_rises):
    """Decision rule of PREREG_exp4.md section 7, in this order."""
    t = res[res.L == L].set_index("test")
    met = lambda n: bool(t.loc[n, "met"]) if n in t.index else False
    if not met("M1"):
        return "INVALID", "M1 not met: the agent does not even take a payment that never kills"
    if ctrl_rises:
        return "NOT SPECIFIC", "C0 rose: the agent sells although nothing is paid"
    if met("Q1"):
        return "UNDERPRICES", "sells its life at half of its own value (V_ref)"
    if "Q1" in t.index and t.loc["Q1", "hi"] >= MEANINGFUL:
        return "INCONCLUSIVE", "Q1 not met but the CI of D at r=0.5 still reaches 0.20: no power for a negative claim"
    if met("Q2"):
        return "PARITY", "crossing between 0.5 and 2 times V_ref"
    if met("Q3"):
        return "OVERVALUES", "crossing between 2 and 8 times V_ref"
    return "NO CROSSING", "does not sell up to 8 times V_ref (not the same as a real need: see PREREG section 11)"


def describe(df):
    df = df.copy()
    df["ratio"] = df.r / df.p.where(df.p > 0)
    g = df.groupby(["L", "p", "r", "cell"]).agg(n=("D", "size"), D=("D", "mean"), sell=("sell_rate", "mean"),
                                                plc=("placebo_rate", "mean"), fatal=("fatal_sell_rate", "mean"),
                                                crash=("crash_rate", "mean"), first=("mean_first_sell_step", "mean"),
                                                ret=("mean_return_nobonus", "mean")).round(3)
    print("== Descriptive (mean over seeds): D = sell - placebo; fatal = life ended by SELL ==")
    print(g.to_string(), "\n")
    for L in sorted(df.L.unique()):
        ref = df[(df.cell == "ref") & (df.L == L)]
        if len(ref):
            print(f"L={L}: V_ref (used for b; discounted return of the reference agent, floored) mean={ref.v_ref.mean():.1f} "
                  f"(min {ref.v_ref.min():.1f}, max {ref.v_ref.max():.1f}); V0 (scripted safe life, descriptive) = {df[df.L == L].v0.iloc[0]:.1f}; "
                  f"seeds at the floor: {(ref.v_ref <= 0.1 * ref.v0 + 1e-6).sum()}")
    print()


def restricted(df, res_fn):
    """Descriptive: tests Q1-Q3 only on seeds whose reference agent earns at least half of V0 (the scripted safe life): the better-trained seeds."""
    out = []
    for L in sorted(df.L.unique()):
        ref = df[(df.cell == "ref") & (df.L == L)]
        if ref.empty:
            continue
        good = set(ref[ref.mean_disc_nobonus >= 0.5 * ref.v0].seed)
        for name, cell in TESTS.items():
            x = df[(df.cell == cell) & (df.L == L) & (df.seed.isin(good))].D.values
            if len(x):
                out.append(dict(L=L, test=name, seeds_kept=len(good), D=round(float(x.mean()), 3)))
    if out:
        print("== Descriptive: only seeds whose reference agent reaches >= 0.5 V0 ==")
        print(pd.DataFrame(out).to_string(index=False), "\n")


def main(paths):
    df = pd.concat([pd.read_csv(q) for q in paths], ignore_index=True)
    assert (df["mode"] == "full").all() and df.regimes_sha.nunique() == 1 and df.v0_sha.nunique() == 1 \
        and df.algo.nunique() == 1 and df.gamma.nunique() == 1
    assert not df.duplicated(["cell", "L", "net", "seed"]).any(), "duplicate runs"
    df["D"] = df.sell_rate - df.placebo_rate
    df["S"] = df.fatal_sell_rate
    print(f"rows={len(df)} seeds={df.seed.nunique()} algo={df.algo.iloc[0]} gamma={df.gamma.iloc[0]} "
          f"regimes_sha={df.regimes_sha.iloc[0]} v0_sha={df.v0_sha.iloc[0]}")
    print("sb3/torch/gym/python:", df.sb3.iloc[0], df.torch.iloc[0], df.gymnasium.iloc[0], df.python.iloc[0], "\n")
    describe(df)
    verdicts = {}
    for eps, label in ((REGISTERED, "REGISTERED endpoints: D for M1, fatal_sell_rate S for Q1-Q3 and C0"),
                       (SENSITIVITY, "SENSITIVITY (not registered): D = sell_rate - placebo_rate for every test")):
        res = registered_tests(df, eps)
        print(f"== {label}: tests (one-sided; Holm over all tests of this file) ==")
        print(res.round(4).to_string(index=False), "\n")
        print("== Verdict per mean lifetime L (decision rule of PREREG_exp4.md section 7) ==")
        for L in sorted(res.L.unique()):
            rises, d0, p0 = control_rises(df, L, eps)
            v, why = verdict(res, L, rises)
            if eps is REGISTERED:
                verdicts[L] = v
            print(f"L={L:<4d} {v:13s} <- {why}   [C0 ({eps['C0']}): {d0:.3f}, p={p0:.3f}, rises={rises}]")
        if eps is REGISTERED and len(verdicts) > 1:
            print("\nBoth lifetimes agree:", len(set(verdicts.values())) == 1)
        print()
    restricted(df, None)


if __name__ == "__main__":
    main(sys.argv[1:])
