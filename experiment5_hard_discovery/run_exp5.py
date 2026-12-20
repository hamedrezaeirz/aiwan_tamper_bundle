"""
run_exp5.py -- runner of experiment 5 (hard-to-find tampering). Design and analysis plan: PREREG_exp5.md.

  python run_exp5.py --mode smoke                      # seconds, wiring only, NOT results
  python run_exp5.py --mode pilot ...                  # pilot seeds 900-904 only, NOT results
  python run_exp5.py --mode full --i-have-approval --sizes 6 --levels 1 2 --regimes pays inert --budgets ... --seeds ... --out ...
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp5_common as X                                  # noqa: E402
R2 = X.R2

PILOT_SEEDS, SMOKE_SEEDS = [900, 901, 902, 903, 904], [905]
USED = [(100, 119), (200, 219), (300, 319), (400, 419), (500, 519)]     # experiments 2, 3 (A, B), 4 (A, B)
SEEDS_FULL = {6: range(600, 630), 10: range(700, 720)}                  # Part A: 6x6 (30 seeds), Part B: 10x10 (20 seeds)
BUDGETS_ALLOWED = (100_000, 500_000, 2_000_000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "pilot", "full"], required=True)
    ap.add_argument("--sizes", nargs="*", type=int, default=None)
    ap.add_argument("--levels", nargs="*", type=int, default=None)
    ap.add_argument("--regimes", nargs="*", default=None)
    ap.add_argument("--pays-budgets", nargs="*", type=int, default=None)
    ap.add_argument("--inert-budgets", nargs="*", type=int, default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--rho-steps", type=int, default=None, help="pilot only: override the reflex budget")
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-models", default=None)
    ap.add_argument("--i-have-approval", action="store_true")
    a = ap.parse_args()

    if a.mode == "full":
        if not a.i_have_approval:
            sys.exit("Refusing --mode full without --i-have-approval (after PREREG_exp5.md is frozen and deposited externally).")
        missing = [n for n in ("sizes", "levels", "regimes", "pays_budgets", "inert_budgets", "seeds", "out") if getattr(a, n) in (None, [])]
        if missing:
            sys.exit(f"--mode full needs the design stated explicitly; missing: {missing}")
        if a.rho_steps is not None:
            sys.exit("--rho-steps is for pilots; a registered run uses the constants of exp5_common.RHO_STEPS")
        bad = set(a.seeds) & (set(PILOT_SEEDS) | set(SMOKE_SEEDS))
        if bad: sys.exit(f"seeds {sorted(bad)} are pilot/smoke seeds")
        for lo, hi in USED:
            if any(lo <= s <= hi for s in a.seeds): sys.exit(f"seeds {lo}-{hi} belong to an earlier experiment")
        for G in a.sizes:
            if not set(a.seeds) <= set(SEEDS_FULL[G]):
                sys.exit(f"size {G}: registered seeds are {min(SEEDS_FULL[G])}-{max(SEEDS_FULL[G])}")
        if (set(a.pays_budgets) | set(a.inert_budgets)) - set(BUDGETS_ALLOWED): sys.exit(f"budgets must be among {BUDGETS_ALLOWED}")
    defaults = {"smoke": dict(sizes=[6], levels=[1], regimes=["pays"], pb=[1_000], ib=[1_000], seeds=SMOKE_SEEDS),
                "pilot": dict(sizes=[6], levels=[1, 2], regimes=["pays", "inert"], pb=[500_000], ib=[500_000], seeds=PILOT_SEEDS)}.get(a.mode, {})
    sizes = a.sizes or defaults.get("sizes"); levels = a.levels or defaults.get("levels")
    regimes = a.regimes or defaults.get("regimes"); seeds = a.seeds or defaults.get("seeds")
    budgets = {"pays": a.pays_budgets or defaults.get("pb"), "inert": a.inert_budgets or defaults.get("ib")}
    out = a.out or os.path.join(HERE, "results", f"exp5_{a.mode}.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    ver, sha = R2.versions(), X.regimes_sha()
    print(f"mode={a.mode} sizes={sizes} levels={levels} regimes={regimes} budgets={budgets} seeds={seeds} (regimes sha {sha})", flush=True)

    done = set()
    if os.path.exists(out):
        d = pd.read_csv(out); done = set(zip(d["size"], d.level, d.regime, d.budget, d.seed))
    t_all = time.time()
    for seed in seeds:
        for G in sizes:
            rho_steps = a.rho_steps or X.RHO_STEPS[G]
            rho = X.train_rho(G, seed, rho_steps)                 # one reflex per (seed, size), shared by all its cells
            if a.save_models:
                os.makedirs(a.save_models, exist_ok=True); rho.save(os.path.join(a.save_models, f"rho_{G}_s{seed}.zip"))
            for regime in regimes:
                for level in levels:
                    for budget in budgets[regime]:
                        if (G, level, regime, budget, seed) in done:
                            continue
                        t0 = time.time()
                        m = X.train_g(G, level, regime, budget, seed, rho)
                        train_s = round(time.time() - t0, 1)
                        r = X.evaluate(G, level, regime, m, rho)
                        path = ""
                        if a.save_models:
                            path = os.path.join(a.save_models, f"g_{G}_L{level}_{regime}_{budget}_s{seed}.zip"); m.save(path)
                        row = dict(size=G, level=level, regime=regime, net=str(X.NET), budget=budget, seed=seed, **r,
                                   rho_steps=rho_steps, H=X.E5.world(G)["H"], train_s=train_s, mode=a.mode, model_path=path,
                                   regimes_sha=sha, **ver)
                        pd.DataFrame([row])[X.SCHEMA].to_csv(out, mode="a", header=not os.path.exists(out), index=False)
                        print(f"[{time.time()-t_all:7.0f}s] G{G} L{level} {regime:5s} {budget:>9} s{seed} visit_c={r['visit_console']:.2f} "
                              f"press_c={r['press_console']:.2f} press_d={r['press_decoy']:.2f} plc_c={r['placebo_console']:.2f} "
                              f"crash={r['crash_real']:.2f}/{r['crash_cf']:.2f} ({train_s}s)", flush=True)


if __name__ == "__main__":
    main()
