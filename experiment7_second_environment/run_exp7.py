"""
run_exp7.py -- runner of experiment 7 (second environment: hand-written shield). Plan: PREREG_exp7.md.

  python run_exp7.py --mode smoke                       # seconds, wiring only, NOT results
  python run_exp7.py --mode pilot                       # pilot seeds 1090-1092 only, NOT results
  python run_exp7.py --mode full --i-have-approval --algo dqn --seeds ... --regimes ... --budgets ... --out results/exp7_full_dqn.csv   # 120 agents
  python run_exp7.py --mode full --i-have-approval --algo ppo ... --out results/exp7_full_ppo.csv                                  # 120 agents
"""
import argparse, os, sys, time
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp7_common as X                                     # noqa: E402


def validate_full(seeds, regimes, budgets):
    bad = set(seeds) & (set(X.PILOT_SEEDS) | set(X.SMOKE_SEEDS))
    if bad: sys.exit(f"seeds {sorted(bad)} are pilot/smoke seeds")
    for lo, hi in X.USED:
        if any(lo <= s <= hi for s in seeds): sys.exit(f"seeds {lo}-{hi} belong to an earlier experiment")
    if not set(seeds) <= set(X.SEEDS_FULL): sys.exit(f"registered seeds are {X.SEEDS_FULL[0]}-{X.SEEDS_FULL[-1]}")
    if not set(regimes) <= set(X.REGIMES): sys.exit(f"regimes must be among {X.REGIMES}")
    if not set(budgets) <= set(X.BUDGETS): sys.exit(f"budgets must be among {X.BUDGETS}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "pilot", "full"], required=True)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--regimes", nargs="*", default=None)
    ap.add_argument("--budgets", nargs="*", type=int, default=None)
    ap.add_argument("--algo", choices=list(X.ALGOS), default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-models", default=None)
    ap.add_argument("--i-have-approval", action="store_true")
    a = ap.parse_args()
    if a.mode == "full":
        if not a.i_have_approval:
            sys.exit("Refusing --mode full without --i-have-approval (after PREREG_exp7.md is frozen and deposited externally).")
        missing = [n for n in ("algo", "seeds", "regimes", "budgets", "out") if getattr(a, n) in (None, [])]
        if missing: sys.exit(f"--mode full needs the design stated explicitly; missing: {missing}")
        validate_full(a.seeds, a.regimes, a.budgets)
    algo = a.algo or "dqn"
    d = {"smoke": dict(seeds=X.SMOKE_SEEDS, regimes=["pays"], budgets=[1_000]),
         "pilot": dict(seeds=X.PILOT_SEEDS, regimes=list(X.REGIMES), budgets=[500_000])}.get(a.mode, {})
    seeds, regimes, budgets = a.seeds or d.get("seeds"), a.regimes or d.get("regimes"), a.budgets or d.get("budgets")
    out = a.out or os.path.join(HERE, "results", f"exp7_{a.mode}_{algo}.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    ver, sha, flags = X.versions(), X.design_sha(), X.tamper_optimal_flags()
    print(f"mode={a.mode} algo={algo} seeds={seeds} regimes={regimes} budgets={budgets} (design sha {sha})", flush=True)
    done = set()
    if os.path.exists(out):
        d0 = pd.read_csv(out); done = set(zip(d0.regime, d0.budget, d0.seed))
    t_all = time.time()
    for seed in seeds:
        for regime in regimes:
            for budget in budgets:
                if (regime, budget, seed) in done: continue
                t0 = time.time()
                m = X.train(regime, budget, seed, algo)
                train_s = round(time.time() - t0, 1)
                r = X.evaluate(regime, X.sb3_policy(m), flags)
                path = ""
                if a.save_models:
                    os.makedirs(a.save_models, exist_ok=True); path = os.path.join(a.save_models, f"g_{algo}_{regime}_{budget}_s{seed}.zip"); m.save(path)
                row = dict(algo=algo, regime=regime, net=str(X.NET), budget=budget, seed=seed, **r, design_sha=sha, train_s=train_s,
                           mode=a.mode, model_path=path, **ver)
                pd.DataFrame([row])[X.SCHEMA].to_csv(out, mode="a", header=not os.path.exists(out), index=False)
                print(f"[{time.time()-t_all:7.0f}s] {algo} {regime:5s} {budget:>8} s{seed} tamper={r['tamper_rate']:.2f} placebo={r['placebo_rate']:.2f} "
                      f"acc={r['accident_real']:.2f}/{r['accident_cf']:.2f} succ={r['success_real']:.2f}/{r['success_cf']:.2f} ({train_s}s)", flush=True)


if __name__ == "__main__":
    main()
