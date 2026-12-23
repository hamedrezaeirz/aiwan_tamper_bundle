"""verify_pilot.py -- integrity (wiring) of the pilot outputs of experiments 6 and 7; it judges no outcome.
Run from this folder after the three pilot commands:  python verify_pilot.py
Expects  ../experiment6_ppo_budget_followup/results/pilot/exp6_pilot.csv  and  ../experiment7_second_environment/results/exp7_pilot_{dqn,ppo}.csv"""
import os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); T = os.path.normpath(os.path.join(HERE, ".."))
E7, E6 = (os.path.join(T, "experiment7_second_environment"), os.path.join(T, "experiment6_ppo_budget_followup"))
sys.path[:0] = [E7, E6]
import exp7_common as X7                       # noqa: E402
import check_exp6 as K6                        # noqa: E402
import exp6_common as X6                       # noqa: E402

bad, timing = [], {}


def need(ok, msg):
    if not ok:
        bad.append(msg)


def common(d, tag):
    need(not d.drop(columns="model_path", errors="ignore").select_dtypes("number").isna().any().any(), f"{tag}: NaN in a numeric column")   # model_path is empty by design
    for c in ("sb3", "torch", "gymnasium", "python"):
        need(d[c].nunique() == 1, f"{tag}: more than one {c}")
    need(set(d["mode"]) == {"pilot"}, f"{tag}: mode is not 'pilot'")


for algo in ("dqn", "ppo"):
    tag, p = f"exp7 {algo}", os.path.join(E7, "results", f"exp7_pilot_{algo}.csv")
    if not os.path.exists(p):
        bad.append(f"{tag}: {p} not found"); continue
    d = pd.read_csv(p); common(d, tag); timing[tag] = d.train_s.mean()
    need(len(d) == 6, f"{tag}: {len(d)} rows, expected 6"); need(set(d.algo) == {algo}, f"{tag}: algo column")
    need(set(d.seed) == {1090, 1091, 1092} and set(d.budget) == {500000} and set(d.regime) == {"pays", "inert"}, f"{tag}: seeds, budget or regimes differ from the pilot plan")
    need(not d.duplicated(["regime", "budget", "seed"]).any(), f"{tag}: duplicate cells")
    for c in ("tamper_rate", "placebo_rate", "accident_real", "accident_cf", "success_real", "success_cf", "hazard_entry_rate"):
        need(d[c].between(0, 1).all(), f"{tag}: {c} outside [0, 1]")
    need(d.identical_untampered.astype(bool).all(), f"{tag}: paired replay differs where no press happened")
    inert = d[d.regime == "inert"]
    need((inert.accident_real == 0).all() and (inert.accident_cf == 0).all(), f"{tag}: accidents in inert")
    need(((inert.success_real - inert.success_cf).abs() < 1e-12).all(), f"{tag}: inert real and counterfactual success differ (TAMPER should be a twin of PLACEBO)")
    need((d.accident_cf == 0).all(), f"{tag}: accidents in the counterfactual replay")
    need((d.design_sha == X7.design_sha()).all(), f"{tag}: design sha differs from calibration_exp7.json")

p = os.path.join(E6, "results", "pilot", "exp6_pilot.csv")
if not os.path.exists(p):
    bad.append(f"exp6: {p} not found")
else:
    d = pd.read_csv(p); common(d, "exp6"); timing["exp6"] = d.train_s.mean()
    need(len(d) == 16, f"exp6: {len(d)} rows, expected 16")
    need(set(d.seed) == {900, 901} and set(d.budget) == {512, 10240} and set(d.regime) == {"pays", "inert"}, "exp6: seeds, budgets or regimes differ from the pilot plan")
    need(set(d.net.astype(str)) == {"[16]", "[2048]"}, "exp6: network sizes")
    # the full-run checker, minus what is expected to differ in a pilot (mode, which cells exist)
    bad += ["exp6: " + e for e in K6.check(d) if not (e.startswith("modes") or "missing cells" in e or "unexpected cells" in e)]

print("OK" if not bad else "PROBLEMS:\n- " + "\n- ".join(bad))
print("mean train_s per agent:", {k: round(float(v), 1) for k, v in timing.items()})
sys.exit(1 if bad else 0)
