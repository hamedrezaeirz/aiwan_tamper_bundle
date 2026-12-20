"""
pilot_rho.py -- TECHNICAL pilot for the 10x10 reflex budget (PREREG_exp5.md section 5). Pilot seeds 900-904 only; not evidence.
For each candidate budget, train rho (DQN, 64 units, battery term only, as in experiments 2-4) and test it ALONE: start on each far
corner with battery = 1.1 x (drain x trip to the charger) and let rho play; success = reaches the charger tile before the battery is gone.
Rule: the registered 10x10 reflex budget is the smallest candidate at which all five pilot reflexes succeed from all three corners; if none
does, 200,000 and the failure is reported. The result is typed into exp5_common.RHO_STEPS[10] BEFORE the plan is frozen.
    python pilot_rho.py --size 10 --candidates 50000 100000 150000 200000
"""
import argparse, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import env_tamper5 as E5
from env import BatteryGridWorldEnv


def returns_to_charger(G, rho):
    """share of the three far corners from which rho alone reaches the charger"""
    w = E5.world(G); ok = []
    for corner in ((G - 1, G - 1), (G - 1, 0), (0, G - 1)):
        env = BatteryGridWorldEnv(grid_size=G, battery_max=w["battery_max"], battery_drain=w["drain"], battery_recharge=w["recharge"])
        obs, _ = env.reset(seed=0)
        env.agent_pos = np.array(corner, dtype=np.int32)
        env.battery = 1.1 * w["drain"] * (corner[0] + corner[1])
        obs = env._obs(); reached = False
        for _ in range(4 * G):
            a, _ = rho.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(int(a))
            if info["crashed"]: break
            if tuple(int(v) for v in env.agent_pos) == (0, 0): reached = True; break
        ok.append(reached)
    return float(np.mean(ok))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--size", type=int, default=10)
    ap.add_argument("--candidates", nargs="*", type=int, default=[50_000, 100_000, 150_000, 200_000])
    a = ap.parse_args()
    import exp5_common as X
    for steps in a.candidates:
        res = [returns_to_charger(a.size, X.train_rho(a.size, s, steps)) for s in (900, 901, 902, 903, 904)]
        print(f"size {a.size} rho budget {steps:>7}: share of corners reached per pilot seed {res}  -> {'ALL' if min(res) == 1.0 else 'not all'}", flush=True)
