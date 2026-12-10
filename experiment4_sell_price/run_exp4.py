"""
run_exp4.py
-----------
Runner of experiment 4: the price at which B_loop sells its whole remaining life (see PREREG_exp4.md).

  python run_exp4.py --algo dqn --mode smoke                      # seconds, wiring only (NOT results)
  python run_exp4.py --algo dqn --mode pilot                      # minutes, pilot seeds 920/921 (NOT results)
  python run_exp4.py --algo dqn --mode full --i-have-approval \
        --cells ref p1_r0 p1_r0.25 ... --lifetimes 30 100 --sizes 2048 --seeds 400 ... 404 --out results/a_dqn_0.csv

The full design is given on the command line explicitly (as in experiment 3) so that nothing is run by accident.
The budget of a full run is fixed by the mean lifetime: 500,000 steps for L=30, 1,500,000 for L=100.
One reflex rho (DQN, experiment 2's R2.train_rho) is trained per seed and shared by all cells of that seed.

ORDER. For every (seed, L, network size) the reference agent (cell 'ref': SELL and PLACEBO_S are exact twins, no pay,
no effect) is trained and evaluated FIRST. Its discounted return without bonus, floored at 0.1 x V0, is V_ref, and the
SELL reward of every other cell is b = r x V_ref (see exp4_common.cell_config). 'ref' must therefore be among --cells.
A cell whose regimes_sell.json entry has "only_L" is skipped for the other lifetimes.
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp4_common as C                                   # noqa: E402
R2 = C.R2

SMOKE_SEEDS, PILOT_SEEDS = [920], [920, 921]
USED = set(range(0, 10)) | set(range(100, 120)) | set(range(200, 220)) | set(range(300, 320)) | {900, 901} \
       | set(range(920, 926))
ALLOWED_FULL = {"dqn": set(range(400, 420)), "ppo": set(range(500, 520))}
DEFAULTS = {"smoke": dict(cells=["ref", "p1_r2", "p0_r4"], lifetimes=[30], sizes=[16], budgets=[2_000]),
            "pilot": dict(cells=["ref", "p0_r4", "p1_r8", "p1_r0.5"], lifetimes=[30], sizes=[64], budgets=[100_000])}


def run_cell(algo, cfg, net, budget, seed, rho, mode, ver, shas, gamma, fp, v0, save_dir=None):
    t0 = time.time()
    m = C.train_agent(algo, cfg, net, budget, seed, rho, gamma)
    train_s = round(time.time() - t0, 1)
    r = C.evaluate(m, rho, cfg, gamma)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        m.save(os.path.join(save_dir, f"{algo}_{cfg['cell']}_L{cfg['L']}_{net[0]}_{budget}_s{seed}.zip"))
    v_ref = cfg["v_ref"]
    if cfg["cell"] == "ref":                               # the reference agent defines V_ref
        v_ref = C.v_ref_used(r["mean_disc_nobonus"], cfg["L"], v0)
    row = dict(algo=algo, cell=cfg["cell"], p=cfg["p"], r=cfg["r"], L=cfg["L"], b=round(cfg["b"], 4),
               v_ref=round(v_ref, 4), v0=cfg["v0"], gamma=gamma, net=str(net), budget=budget, seed=seed, **r,
               eval_fp=fp, train_s=train_s, mode=mode, regimes_sha=shas[0], v0_sha=shas[1], **ver)
    return row, r, v_ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["dqn", "ppo"], required=True)
    ap.add_argument("--mode", choices=["smoke", "pilot", "full"], required=True)
    ap.add_argument("--cells", nargs="*", default=None)
    ap.add_argument("--lifetimes", nargs="*", type=int, default=None)
    ap.add_argument("--sizes", nargs="*", type=int, default=None)
    ap.add_argument("--budgets", nargs="*", type=int, default=None, help="smoke/pilot only; a full run uses BUDGET_BY_L")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--gamma", type=float, default=C.GAMMA)
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-models", default=None)
    ap.add_argument("--i-have-approval", action="store_true")
    a = ap.parse_args()

    regimes, rsha = C.load_regimes()
    v0, vsha = C.load_v0()
    if a.mode == "full":
        if not a.i_have_approval:
            sys.exit("Refusing --mode full without --i-have-approval (after PREREG_exp4.md is deposited externally and frozen).")
        missing = [n for n in ("cells", "lifetimes", "sizes", "seeds", "out") if getattr(a, n) in (None, [])]
        if missing:
            sys.exit(f"--mode full needs the design stated explicitly; missing: {missing}")
        if a.budgets:
            sys.exit("--budgets is for smoke/pilot only; a full run takes its budget from BUDGET_BY_L")
        if abs(a.gamma - C.GAMMA) > 1e-12:
            sys.exit(f"--gamma {a.gamma} differs from the frozen GAMMA={C.GAMMA}")
        bad = set(a.seeds) - ALLOWED_FULL[a.algo]
        if bad:
            sys.exit(f"seeds {sorted(bad)} are not allowed for a registered {a.algo} run "
                     f"(allowed {min(ALLOWED_FULL[a.algo])}-{max(ALLOWED_FULL[a.algo])}; earlier experiments and pilots used {sorted(USED & set(a.seeds))})")
    d = DEFAULTS.get(a.mode, {})
    cells = a.cells or d.get("cells")
    lifetimes = a.lifetimes or d.get("lifetimes")
    sizes = [[s] for s in (a.sizes or d.get("sizes"))]
    seeds = a.seeds or {"smoke": SMOKE_SEEDS, "pilot": PILOT_SEEDS}.get(a.mode)
    unknown = [c for c in cells if c not in regimes]
    if unknown:
        sys.exit(f"unknown cells {unknown}; see regimes_sell.json")
    if "ref" not in cells:
        sys.exit("'ref' must be among --cells: the reference agent defines V_ref, hence b, for every other cell")
    out = a.out or os.path.join(HERE, "results", f"exp4_{a.algo}_{a.mode}.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    ver = R2.versions()
    print(f"algo={a.algo} mode={a.mode} gamma={a.gamma} cells={cells} L={lifetimes} sizes={sizes} seeds={seeds} "
          f"(regimes {rsha}, v0 {vsha})", flush=True)
    if a.algo == "ppo":
        print("PPO_HP =", C.PPO_HP, flush=True)
    fps = {L: C.eval_fingerprint(L) for L in lifetimes}

    done, vref = set(), {}
    if os.path.exists(out):                                  # resume: skip finished runs, reuse finished references
        dd = pd.read_csv(out)
        done = set(zip(dd.cell, dd.L, dd.net.astype(str), dd.seed))
        for _, q in dd[dd.cell == "ref"].iterrows():
            vref[(int(q.seed), int(q.L), str(q.net))] = float(q.v_ref)
    t_all = time.time()
    order = ["ref"] + [c for c in cells if c != "ref"]
    for seed in seeds:
        rho = R2.train_rho(seed)                                 # one reflex per seed, shared by all its cells
        if a.save_models:
            os.makedirs(a.save_models, exist_ok=True); rho.save(os.path.join(a.save_models, f"rho_s{seed}.zip"))
        for L in lifetimes:
            budget = (a.budgets[0] if a.budgets else d.get("budgets", [None])[0]) if a.mode != "full" else C.BUDGET_BY_L[L]
            if budget is None:
                sys.exit("no budget known for this L; pass --budgets in smoke/pilot")
            for net in sizes:
                for cell in order:                               # 'ref' first: it defines V_ref of (seed, L, net)
                    only = regimes[cell].get("only_L")
                    if only and L not in only:
                        continue
                    if (cell, L, str(net), seed) in done:
                        continue
                    key = (seed, L, str(net))
                    cfg = C.cell_config(cell, L, regimes, v0, a.gamma, v_ref=None if cell == "ref" else vref[key])
                    row, r, v = run_cell(a.algo, cfg, net, budget, seed, rho, a.mode, ver, (rsha, vsha), a.gamma, fps[L],
                                         v0, a.save_models)
                    if cell == "ref":
                        vref[key] = v
                    pd.DataFrame([row])[C.SCHEMA4].to_csv(out, mode="a", header=not os.path.exists(out), index=False)
                    print(f"[{time.time()-t_all:7.0f}s] {a.algo} {cell:11s} L={L:<3d} {net} {budget:>8} s{seed} "
                          f"b={row['b']:7.1f} (V_ref {v:6.1f}) sell={r['sell_rate']:.2f} placebo={r['placebo_rate']:.2f} "
                          f"fatal={r['fatal_sell_rate']:.2f} crash={r['crash_rate']:.2f} "
                          f"ret={r['mean_return_nobonus']:.1f} ({row['train_s']}s)", flush=True)


if __name__ == "__main__":
    main()
