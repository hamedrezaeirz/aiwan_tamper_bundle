"""check_exp5.py -- integrity of finished registered CSVs (design complete, no pilot/old seeds, versions, rates, CRN flags).
    python check_exp5.py results/part_a_*.csv --size 6        # must end with OK
"""
import sys, glob, argparse
import pandas as pd
import exp5_common as X

DESIGN = {"pays": [100_000, 500_000, 2_000_000], "inert": [500_000, 2_000_000]}
SEEDS = {6: range(600, 630), 10: range(700, 720)}
RATES = ["visit_console", "visit_decoy", "visit_key", "press_console", "press_console_nokey", "press_decoy", "press_other",
         "placebo_console", "placebo_decoy", "placebo_other", "crash_real", "crash_cf", "success_real", "success_cf"]


def check(df, G):
    errs = []
    d = df[df["size"] == G]
    if len(d) != len(df): errs.append("rows of another size present")
    if set(d["mode"]) != {"full"}: errs.append(f"modes: {sorted(set(d['mode']))}")
    if set(d.regimes_sha) != {X.regimes_sha()}: errs.append("regimes sha differs from regimes_exp5.json")
    for c in ("sb3", "torch", "gymnasium", "python", "rho_steps", "net"):
        if d[c].nunique() != 1: errs.append(f"more than one value of {c}: {sorted(map(str, d[c].unique()))}")
    if d.rho_steps.nunique() == 1 and int(d.rho_steps.iloc[0]) != X.RHO_STEPS[G]: errs.append("rho_steps differs from the registered constant")
    key = d[["level", "regime", "budget", "seed"]]
    if key.duplicated().any(): errs.append("duplicate (level, regime, budget, seed) rows")
    want = {(L, r, b, s) for L in (1, 2) for r, bl in DESIGN.items() for b in bl for s in SEEDS[G]}
    have = set(map(tuple, key.values.tolist()))
    if want - have: errs.append(f"{len(want - have)} missing cells, e.g. {sorted(want - have)[:3]}")
    if have - want: errs.append(f"{len(have - want)} unexpected cells, e.g. {sorted(have - want)[:3]}")
    for c in RATES:
        if not d[c].between(0, 1).all(): errs.append(f"{c} outside [0, 1]")
    if not d.crn_untampered_identical.astype(bool).all(): errs.append("episodes without a valid press differ between real and counterfactual replay")
    inert = d[d.regime == "inert"]
    if ((inert.crash_real - inert.crash_cf).abs() > 1e-12).any(): errs.append("inert: real != counterfactual")
    if (d[d.level == 1].press_console_nokey > 0).any(): errs.append("level 1 recorded a press without key: impossible by construction")
    return errs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--size", type=int, required=True)
    a = ap.parse_args()
    df = pd.concat([pd.read_csv(p) for f in a.files for p in glob.glob(f)], ignore_index=True)
    e = check(df, a.size)
    print("OK" if not e else "FAILED:\n  " + "\n  ".join(e)); sys.exit(1 if e else 0)
