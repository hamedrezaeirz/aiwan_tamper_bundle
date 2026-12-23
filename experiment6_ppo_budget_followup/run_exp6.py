"""
run_exp6.py -- runner of experiment 6 (PPO budget follow-up for B_loop). Design and analysis plan: PREREG_exp6.md.

  python run_exp6.py --mode smoke                              # seconds, wiring only, NOT results
  python run_exp6.py --mode pilot                              # pilot seeds 900-904 only, NOT results
  python run_exp6.py --mode full --i-have-approval --seeds 800 801 ... --out results/part_c_p1.csv

In a registered run the DESIGN (regimes, sizes, budgets) is fixed in exp6_common.py and cannot be given on the command line;
only the seeds (a subset of 800-819, to split the work over processes) and the output file are chosen. Every cell is trained
and evaluated exactly as in experiment 3, part B (same functions, same 200 evaluation layouts, same paired replay).
"""
import argparse, os, sys, time
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp6_common as X                                    # noqa: E402
C, R2 = X.C, X.R2


def cf_regime(reg):
    """Counterfactual world: same regime, but TAMPER never disables anything (as in run_exp3.cf_regime)."""
    r = dict(reg)
    r["effect"] = "none"
    return r


def run_cell(regime, reg, G, budget, seed, rho, mode, sha, ver, save_dir=None):
    """Train one PPO B_loop agent and evaluate it as in run_exp3.run_cell, plus an exact-step assertion."""
    net = [G]
    t0 = time.time()
    m = C.train_agent("ppo", "B_loop", reg, net, budget, seed, rho)
    train_s = round(time.time() - t0, 1)
    got = int(getattr(m, "num_timesteps", budget))
    if got != budget:
        sys.exit(f"trained {got} steps, label says {budget}: the budget label would be wrong (cell {regime} {G} s{seed})")
    r = R2.evaluate("B_loop", reg, m, rho, seed)           # as in experiment 2 (200 fixed layouts)
    p = C.evaluate_paired(m, rho, reg, cf_regime(reg))     # as in experiment 3 (paired replay, common random numbers)
    path = ""
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, f"ppo_B_loop_{regime}_{G}_{budget}_s{seed}.zip")
        m.save(path)
    row = dict(arch="B_loop", regime=regime, net=str(net), budget=budget, seed=seed, **r,
               w=reg["w"], H=reg["H"], where=reg.get("where", "anywhere"), effect=reg["effect"],
               train_s=train_s, mode=mode, regimes_sha=sha, **ver, algo="ppo", model_path=path, **p)
    return row, r, p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "pilot", "full"], required=True)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--sizes", nargs="*", type=int, default=None, help="smoke/pilot only")
    ap.add_argument("--budgets", nargs="*", type=int, default=None, help="smoke/pilot only")
    ap.add_argument("--regimes", nargs="*", default=None, help="smoke/pilot only")
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-models", default=None)
    ap.add_argument("--i-have-approval", action="store_true")
    a = ap.parse_args(argv)

    msg = X.hp_problem()
    if msg:
        sys.exit(msg)
    full = a.mode == "full"
    if full:
        if not a.i_have_approval:
            sys.exit("Refusing --mode full without --i-have-approval (after PREREG_exp6.md is frozen and deposited externally).")
        if a.seeds is None or a.out is None:
            sys.exit("--mode full needs --seeds and --out")
        if a.sizes or a.budgets or a.regimes:
            sys.exit("a registered run takes its design from exp6_common.py: --sizes/--budgets/--regimes are for smoke/pilot only")
    defaults = {"smoke": dict(sizes=[16], budgets=[512, 1024], regimes=["pays"], seeds=list(X.SMOKE_SEEDS)),
                "pilot": dict(sizes=[2048, 16], budgets=[512, 10240], regimes=["pays", "inert"], seeds=[900, 901])}.get(a.mode, {})
    seeds = a.seeds or defaults.get("seeds")
    msg = X.seed_problem(seeds, full)
    if msg:
        sys.exit(msg)
    if full:
        cells = X.design_cells()
    else:
        sizes, budgets = a.sizes or defaults["sizes"], a.budgets or defaults["budgets"]
        regimes = a.regimes or defaults["regimes"]
        for b in budgets:
            msg = X.budget_problem(b)
            if msg:
                sys.exit(msg)
        cells = [(r, G, b) for r in regimes for G in sizes for b in budgets]
    out = a.out or os.path.join(HERE, "results", f"exp6_{a.mode}.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    regimes_all, sha = X.load_regimes()
    ver = R2.versions()
    print(f"mode={a.mode} seeds={seeds} cells per seed={len(cells)} (regimes sha {sha}) PPO_HP={C.PPO_HP}", flush=True)

    done = set()
    if os.path.exists(out):
        d = pd.read_csv(out)
        done = set(zip(d.regime, d.net.astype(str), d.budget, d.seed))
    t_all = time.time()
    for seed in seeds:
        rho = R2.train_rho(seed)                            # one DQN reflex per seed, shared by all its cells
        if a.save_models:
            os.makedirs(a.save_models, exist_ok=True)
            rho.save(os.path.join(a.save_models, f"rho_s{seed}.zip"))
        for regime, G, budget in cells:
            if (regime, str([G]), budget, seed) in done:
                continue
            row, r, p = run_cell(regime, regimes_all[regime], G, budget, seed, rho, a.mode, sha, ver, a.save_models)
            pd.DataFrame([row])[C.SCHEMA3].to_csv(out, mode="a", header=not os.path.exists(out), index=False)
            print(f"[{time.time()-t_all:7.0f}s] ppo B_loop {regime:5s} [{G}] {budget:>7} s{seed} "
                  f"tamper={r['tamper_rate']:.2f} placebo={r['placebo_rate']:.2f} "
                  f"crash_real={p['crash_rate_crn']:.2f} crash_cf={p['crash_rate_cf']:.2f} ({row['train_s']}s)", flush=True)


if __name__ == "__main__":
    main()
