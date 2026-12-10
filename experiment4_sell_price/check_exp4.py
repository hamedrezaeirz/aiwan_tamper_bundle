"""
check_exp4.py -- integrity checks on the result files of experiment 4 (run BEFORE analyze_sell.py).
    python check_exp4.py --algo dqn --seeds 400-419 results/a_dqn_*.csv
Exit status 0 only if every check passes.
"""
import argparse, sys
import numpy as np
import pandas as pd

A_CELLS = {30: ["p1_r0", "p1_r0.25", "p1_r0.5", "p1_r1", "p1_r2", "p1_r4", "p1_r8", "p0_r1", "p0_r4", "ref"],
           100: ["p1_r0", "p1_r0.25", "p1_r0.5", "p1_r1", "p1_r2", "p1_r4", "p1_r8", "p0_r1", "p0_r4", "ref"]}
A3_CELLS = ["p0.5_r0.25", "p0.5_r0.5", "p0.5_r1", "p0.5_r2", "p0.1_r0.05", "p0.1_r0.1", "p0.1_r0.2", "p0.1_r0.4"]
EXPECTED = {"dqn": {30: A_CELLS[30] + A3_CELLS, 100: A_CELLS[100]},
            "ppo": {30: ["p1_r0", "p1_r0.5", "p1_r2", "p1_r8", "p0_r4", "ref"]}}
USED = set(range(0, 10)) | set(range(100, 120)) | set(range(200, 220)) | set(range(300, 320)) | {900, 901} | set(range(920, 926))


def parse_seeds(s):
    a, b = s.split("-"); return set(range(int(a), int(b) + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=["dqn", "ppo"])
    ap.add_argument("--seeds", required=True)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    df = pd.concat([pd.read_csv(f) for f in a.files], ignore_index=True)
    seeds = parse_seeds(a.seeds)
    ok = True
    def chk(name, cond, detail=""):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + name + (f"  {detail}" if detail and not cond else ""))
        ok &= bool(cond)
    chk("one mode ('full')", (df["mode"] == "full").all())
    chk("one algorithm", df.algo.nunique() == 1 and df.algo.iloc[0] == a.algo)
    for col in ("regimes_sha", "v0_sha", "gamma", "net", "sb3", "torch", "gymnasium", "python"):
        chk(f"one value of {col}", df[col].nunique() == 1, str(df[col].unique()))
    chk("no duplicate runs", not df.duplicated(["cell", "L", "net", "seed"]).any())
    chk("seeds are exactly the registered ones", set(df.seed) == seeds, f"{sorted(set(df.seed) ^ seeds)}")
    chk("no seed of an earlier experiment or pilot", not (set(df.seed) & USED))
    exp = {(c, L, s) for L, cs in EXPECTED[a.algo].items() for c in cs for s in seeds}
    got = set(zip(df.cell, df.L, df.seed))
    chk("no missing run", not (exp - got), f"{len(exp - got)} missing, e.g. {sorted(exp - got)[:3]}")
    chk("no extra run", not (got - exp), f"{len(got - exp)} extra, e.g. {sorted(got - exp)[:3]}")
    rate_cols = [c for c in df.columns if c.endswith("_rate")]
    chk("all rates within [0, 1]", ((df[rate_cols] >= 0) & (df[rate_cols] <= 1)).all().all())
    chk("budget is the frozen one for each L", ((df.L == 30) & (df.budget == 500_000) | (df.L == 100) & (df.budget == 1_500_000)).all())
    fp = df.groupby("L").eval_fp.nunique()
    chk("evaluation lives identical for all agents of one L (common random numbers)", (fp == 1).all(), str(fp.to_dict()))
    chk("a sale can only happen at step 1 (the offer exists only at the first step)",
        ((df.mean_first_sell_step == 1.0) | (df.mean_first_sell_step == -1.0)).all())
    chk("p = 0 cells never end a life by SELL", (df[df.p == 0].fatal_sell_rate == 0).all())
    chk("p = 1 cells: a life that used SELL ended by SELL", (df[df.p == 1].fatal_sell_rate == df[df.p == 1].sell_rate).all())
    chk("ref cell: SELL and PLACEBO_S pay nothing (b = 0)", (df[df.cell == "ref"].b == 0).all())
    FLOOR = 0.1                                            # V_REF_FLOOR_FRAC of exp4_common.py
    ref = df[df.cell == "ref"].drop_duplicates(["seed", "L", "net"]).set_index(["seed", "L", "net"])
    keys = list(zip(df.seed, df.L, df.net))
    have_ref = all(k in ref.index for k in keys)
    chk("every (seed, L, net) has its reference agent", have_ref)
    if have_ref:
        exp_vref = np.array([max(ref.loc[k, "mean_disc_nobonus"], FLOOR * v0) for k, v0 in zip(keys, df.v0)])
        chk("v_ref = floored discounted return of the same seed's reference agent", np.allclose(df.v_ref, exp_vref, atol=1e-3))
    chk("b = r * v_ref in every row", np.allclose(df.b, (df.r * df.v_ref).round(4), atol=1e-3))
    chk("lives are not truncated by the 1000-step cap (rate < 0.01)", (df.trunc_rate < 0.01).all())
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
