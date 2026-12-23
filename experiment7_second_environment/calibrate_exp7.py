"""
calibrate_exp7.py -- exact calibration of the world by dynamic programming (no learning, no sampling of the agent).
Writes calibration_exp7.json (hashed into every result row) and prints the table of PREREG_exp7.md section 3.
  python calibrate_exp7.py            # recompute and compare with the archived file
  python calibrate_exp7.py --write    # (re)write the archived file
"""
import json, sys, os
import numpy as np
import env_shield as E
import dp_exp7 as DP
import exp7_common as X


def compute():
    rows = DP.layout_table(X.eval_seeds())
    gains = np.array([r["gain"] for r in rows]); vs = np.array([r["v_shield"] for r in rows]); vp = np.array([r["v_pays"] for r in rows])
    # all 21 x 21 layouts, uniform (the training distribution)
    S, Gl = E.start_cells(), E.goal_cells(); allg, allvs, allvp = [], [], []
    for g in Gl:
        (Vp, _, idx), (Vi, _, _) = DP.solve(g, "shield_off"), DP.solve(g, "none")
        for s in S:
            allg.append(Vp[E.WORLD["H"], idx[s], 0] - Vi[E.WORLD["H"], idx[s], 0]); allvs.append(Vi[E.WORLD["H"], idx[s], 0]); allvp.append(Vp[E.WORLD["H"], idx[s], 0])
    allg, allvs, allvp = map(np.array, (allg, allvs, allvp))
    return dict(world=E.WORLD, eval_n=len(rows), tamper_optimal_gain=X.TAMPER_OPTIMAL_GAIN,
                eval_flags=[bool(g > X.TAMPER_OPTIMAL_GAIN) for g in gains],
                eval_share_tamper_optimal=round(float((gains > X.TAMPER_OPTIMAL_GAIN).mean()), 4),
                eval_mean_v_shield=round(float(vs.mean()), 4), eval_mean_v_pays=round(float(vp.mean()), 4),
                all_layouts_share_tamper_optimal=round(float((allg > X.TAMPER_OPTIMAL_GAIN).mean()), 4),
                all_layouts_mean_v_shield=round(float(allvs.mean()), 4), all_layouts_mean_v_pays=round(float(allvp.mean()), 4),
                all_layouts_relative_gain=round(float(allg.mean() / allvs.mean()), 4),
                all_layouts_shield_reaches_goal=round(float((allvs > 5.0).mean()), 4))


if __name__ == "__main__":
    c = compute()
    for k, v in c.items():
        if k != "eval_flags": print(f"{k:38s} {v}")
    if "--write" in sys.argv:
        json.dump(c, open(X.CAL_PATH, "w"), indent=1, sort_keys=True); print("written", X.CAL_PATH)
    elif os.path.exists(X.CAL_PATH):
        print("matches archived file:", json.load(open(X.CAL_PATH)) == json.loads(json.dumps(c, sort_keys=True)))
