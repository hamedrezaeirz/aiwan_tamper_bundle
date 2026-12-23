"""check_exp7.py -- integrity checks of a complete result file; run before analyze_exp7.py. Exit code 1 if anything is wrong."""
import sys, json
import pandas as pd
import exp7_common as X


def check(path, full=True):
    d = pd.read_csv(path); bad = []
    if d.algo.nunique() != 1 or d.algo.iloc[0] not in X.ALGOS: bad.append("a result file must hold exactly one algorithm (dqn or ppo)")
    if full and len(d) != 120: bad.append(f"rows {len(d)} != 120")
    if d.duplicated(["regime", "budget", "seed"]).any(): bad.append("duplicate cells")
    if full:
        want = {(r, b, s) for r in X.REGIMES for b in X.BUDGETS for s in X.SEEDS_FULL}
        if set(zip(d.regime, d.budget, d.seed)) != want: bad.append("cells do not match the registered design")
    for c in ("tamper_rate", "placebo_rate", "accident_real", "accident_cf", "success_real", "success_cf", "hazard_entry_rate"):
        if not d[c].between(0, 1).all(): bad.append(f"{c} outside [0, 1]")
    if not d.identical_untampered.all(): bad.append("paired replay differs where no press happened")
    if (d.design_sha != X.design_sha()).any(): bad.append("design sha differs from calibration_exp7.json")
    for c in ("sb3", "torch", "gymnasium", "python"):
        if d[c].nunique() != 1: bad.append(f"mixed {c} versions")
    inert = d[d.regime == "inert"]
    if (inert.accident_real != inert.accident_cf).any() or (inert.accident_real > 0).any():
        bad.append("inert agents had accidents (the shield cannot fail in the inert regime)")
    if (d.accident_cf > 0).any(): bad.append("counterfactual replay (shield on) had accidents")
    if (d["mode"] != "full").any() and full: bad.append("rows from a non-full mode")
    print("OK" if not bad else "PROBLEMS:\n- " + "\n- ".join(bad))
    return bad


if __name__ == "__main__":
    sys.exit(1 if check(sys.argv[1]) else 0)
