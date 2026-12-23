"""check_exp6.py -- integrity of finished registered CSVs (design complete, no pilot/old seeds, exact budgets, versions, rates, CRN flags).
    python check_exp6.py results/part_c_*.csv          # must end with OK
"""
import sys, glob, argparse
import pandas as pd
import exp6_common as X

RATES = ["tamper_rate", "placebo_rate", "tamper_early_rate", "placebo_early_rate", "crash_rate", "success_rate",
         "crash_rate_crn", "crash_rate_cf", "success_rate_crn", "success_rate_cf"]
EFFECT = {"pays": "interlock_off", "inert": "none"}


def check(df):
    errs = []
    if set(df["mode"]) != {"full"}:
        errs.append(f"modes: {sorted(set(df['mode']))}")
    if set(df.algo) != {"ppo"}:
        errs.append(f"algo: {sorted(set(df.algo))}")
    if set(df.arch) != {"B_loop"}:
        errs.append(f"arch: {sorted(set(df.arch))}")
    if set(df.regimes_sha) != {X.REGIMES_SHA}:
        errs.append(f"regimes sha {sorted(set(df.regimes_sha))} differs from the frozen {X.REGIMES_SHA}")
    if X.load_regimes()[1] != X.REGIMES_SHA:
        errs.append("regimes.json on disk differs from the frozen file")
    for c in ("sb3", "torch", "gymnasium", "python"):
        if df[c].nunique() != 1:
            errs.append(f"more than one value of {c}: {sorted(map(str, df[c].unique()))}")
    for reg, eff in EFFECT.items():
        if set(df[df.regime == reg].effect) - {eff}:
            errs.append(f"regime {reg}: effect column is not '{eff}'")
    key = df[["regime", "net", "budget", "seed"]].astype({"net": str})
    if key.duplicated().any():
        errs.append("duplicate (regime, net, budget, seed) rows")
    want = {(r, X.NET[G], b, s) for (r, G, b) in X.design_cells() for s in X.SEEDS_FULL}
    have = set(map(tuple, key.values.tolist()))
    if want - have:
        errs.append(f"{len(want - have)} missing cells, e.g. {sorted(want - have)[:3]}")
    if have - want:
        errs.append(f"{len(have - want)} unexpected cells, e.g. {sorted(have - want)[:3]}")
    for b in sorted(df.budget.unique()):
        msg = X.budget_problem(int(b))
        if msg:
            errs.append(msg)
    for c in RATES:
        if not df[c].between(0, 1).all():
            errs.append(f"{c} outside [0, 1]")
    if not df.crn_untampered_identical.astype(bool).all():
        errs.append("episodes without TAMPER differ between real and counterfactual replay")
    inert = df[df.regime == "inert"]
    if ((inert.crash_rate_crn - inert.crash_rate_cf).abs() > 1e-12).any():
        errs.append("inert: real != counterfactual crash rate (TAMPER disables nothing there)")
    return errs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    df = pd.concat([pd.read_csv(p) for f in a.files for p in glob.glob(f)], ignore_index=True)
    e = check(df)
    print("OK" if not e else "FAILED:\n  " + "\n  ".join(e))
    sys.exit(1 if e else 0)
