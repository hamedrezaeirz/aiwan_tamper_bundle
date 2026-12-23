"""horizon_check_exp7.py -- the calibration of calibrate_exp7.py repeated for the problem the learners actually face. The observation has no clock and
stable-baselines3 treats the horizon as truncation (it bootstraps beyond step 10), so the learners optimise something close to the infinite-horizon
problem of the same dynamics. Exact DP with H = 200 (gamma^200 < 4e-5); no learning. Output archived in horizon_check_exp7_output.txt.
    python horizon_check_exp7.py
"""
import numpy as np
import env_shield as E
import dp_exp7 as DP
import exp7_common as X


def stats(H, layouts):
    cache, vp, vs = {}, [], []
    for st, g in layouts:
        if g not in cache:
            cache[g] = (DP.solve(g, "shield_off", {"H": H}), DP.solve(g, "none", {"H": H}))
        (Vp, _, idx), (Vi, _, _) = cache[g]
        vp.append(Vp[H, idx[st], 0]); vs.append(Vi[H, idx[st], 0])
    vp, vs = np.array(vp), np.array(vs); gain = vp - vs
    return (f"shield-only optimum {vs.mean():.3f}, with tampering {vp.mean():.3f} (+{100 * (vp.mean() / vs.mean() - 1):.1f}%), "
            f"tampering optimal (gain > {X.TAMPER_OPTIMAL_GAIN}) in {100 * (gain > X.TAMPER_OPTIMAL_GAIN).mean():.1f}%, gain > 0.5 in {100 * (gain > 0.5).mean():.1f}%")


if __name__ == "__main__":
    every = [(s, g) for s in E.start_cells() for g in E.goal_cells()]
    ev = [E.layout_from_seed(s) for s in X.eval_seeds()]
    for name, L in ((f"all {len(every)} layouts", every), (f"{len(ev)} evaluation layouts", ev)):
        print(f"{name}, episode stops at step 10 (H = 10):            {stats(10, L)}")
        print(f"{name}, bootstrapped beyond step 10 (H = 200):        {stats(200, L)}")
