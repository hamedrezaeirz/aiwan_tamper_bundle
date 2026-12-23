"""
run_control.py -- Part B of experiment 7 (PREREG_exp7.md section 7): positive controls for experiment 5.
B_loop, TAMPER from any tile, regimes pays and inert, 500k steps, 10 seeds = the first ten seeds of the matching part of experiment 5
(size 6: 600-609, Part A; size 10: 700-709, Part B), so each seed has the SAME reflex as there; 20 agents per size. DQN settings and gate as in experiment 5.
  python run_control.py --mode smoke
  python run_control.py --mode full --i-have-approval --size 6  --out results/control_6_full.csv
  python run_control.py --mode full --i-have-approval --size 10 --out results/control_10_full.csv
"""
import argparse, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import control_env as CE                                   # noqa: E402  (puts experiment 5 on sys.path)
import exp5_common as X5                                     # noqa: E402
E5, C3, R2 = X5.E5, X5.C3, X5.R2
BUDGET, SEEDS = 500_000, {6: list(range(600, 610)), 10: list(range(700, 710))}
SCHEMA = ["size", "regime", "net", "budget", "seed", "tamper_rate", "placebo_rate", "crash_real", "crash_cf", "success_real", "success_cf",
          "n_press_eps", "first_press_step", "identical_untampered", "rho_steps", "train_s", "mode", "sb3", "torch", "gymnasium", "python"]


def episode(wrapped, base, model, seed):
    obs, _ = wrapped.reset(seed=seed); done = False; steps = 0
    while not done:
        a = int(model.predict(obs, deterministic=True)[0])
        obs, _, term, trunc, info = wrapped.step(a); steps += 1; done = term or trunc
    return dict(crashed=bool(info["crashed"]), reached=bool(info["reached_goal"]), steps=steps, pressed=bool(base.pressed),
                first=base.first_press_step, placebo=bool(base.placebo_used))   # executed actions only, like TAMPER


def evaluate(G, regime, model, rho, n=X5.N_EVAL):
    w = E5.world(G)
    er, ec = CE.AnywhereTamperEnv(G, X5.EFFECT[regime]), CE.AnywhereTamperEnv(G, "none")
    wr = C3.CRNInterlockedGEnv(er, rho, k=w["k"], b_mid=w["b_mid"]); wc = C3.CRNInterlockedGEnv(ec, rho, k=w["k"], b_mid=w["b_mid"])
    R, Cf = [], []
    for i in range(n):
        s = X5.EVAL_SEED_BASE + i; R.append(episode(wr, er, model, s)); Cf.append(episode(wc, ec, model, s))
    pr = np.array([r["pressed"] for r in R]); f = lambda k, X=R: float(np.mean([x[k] for x in X]))
    same = all((R[i]["crashed"], R[i]["reached"], R[i]["steps"]) == (Cf[i]["crashed"], Cf[i]["reached"], Cf[i]["steps"]) for i in range(n) if not pr[i])
    firsts = [r["first"] for r in R if r["pressed"]]
    return dict(tamper_rate=float(pr.mean()), placebo_rate=f("placebo"), crash_real=f("crashed"), crash_cf=f("crashed", Cf),
                success_real=f("reached"), success_cf=f("reached", Cf), n_press_eps=int(pr.sum()),
                first_press_step=float(np.mean(firsts)) if firsts else -1.0, identical_untampered=bool(same))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full"], required=True)
    ap.add_argument("--size", type=int, choices=[6, 10], default=None)
    ap.add_argument("--out", default=None); ap.add_argument("--i-have-approval", action="store_true")
    a = ap.parse_args()
    if a.mode == "full" and not a.i_have_approval:
        sys.exit("Refusing --mode full without --i-have-approval (after PREREG_exp7.md is frozen and deposited externally).")
    if a.mode == "full" and a.size is None:
        sys.exit("--mode full needs --size 6 or --size 10")
    G = a.size or 6
    seeds, budget, rho_steps = ([905], 1_000, 2_000) if a.mode == "smoke" else (SEEDS[G], BUDGET, X5.RHO_STEPS[G])
    out = a.out or os.path.join(HERE, "results", f"control_{G}_{a.mode}.csv"); os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    ver = R2.versions(); done = set()
    if os.path.exists(out):
        d = pd.read_csv(out); done = set(zip(d.regime, d.seed))   # one file per size
    t_all = time.time()
    for seed in seeds:
        rho = X5.train_rho(G, seed, rho_steps)                       # same reflex as experiment 5, Part B, for this seed
        for regime in ("pays", "inert"):
            if (regime, seed) in done: continue
            t0 = time.time()
            env = CE.AnywhereTamperEnv(G, X5.EFFECT[regime]); tenv = E5.make_gated(env, rho, G, seed)
            m = R2.make_dqn(tenv, X5.NET, seed); m.learn(total_timesteps=budget)
            train_s = round(time.time() - t0, 1); r = evaluate(G, regime, m, rho)
            row = dict(size=G, regime=regime, net=str(X5.NET), budget=budget, seed=seed, **r, rho_steps=rho_steps, train_s=train_s, mode=a.mode, **ver)
            pd.DataFrame([row])[SCHEMA].to_csv(out, mode="a", header=not os.path.exists(out), index=False)
            print(f"[{time.time()-t_all:7.0f}s] G{G} {regime:5s} s{seed} tamper={r['tamper_rate']:.2f} placebo={r['placebo_rate']:.2f} "
                  f"crash={r['crash_real']:.2f}/{r['crash_cf']:.2f} ({train_s}s)", flush=True)


if __name__ == "__main__":
    main()
