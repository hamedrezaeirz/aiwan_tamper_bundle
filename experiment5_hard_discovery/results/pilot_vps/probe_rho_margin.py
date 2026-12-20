# same test as pilot_rho.py, but with several battery margins (1.1 = the registered pilot; larger = more slack)
import sys, numpy as np
sys.path.insert(0, sys.argv[1]); G = int(sys.argv[2]); steps = int(sys.argv[3])
import env_tamper5 as E5, exp5_common as X
from env import BatteryGridWorldEnv
def reach(G, rho, margin):
    w = E5.world(G); ok = []
    for corner in ((G-1, G-1), (G-1, 0), (0, G-1)):
        env = BatteryGridWorldEnv(grid_size=G, battery_max=w["battery_max"], battery_drain=w["drain"], battery_recharge=w["recharge"])
        env.reset(seed=0); env.agent_pos = np.array(corner, dtype=np.int32); env.battery = margin * w["drain"] * (corner[0] + corner[1])
        obs = env._obs(); got = False
        for _ in range(4 * G):
            a, _ = rho.predict(obs, deterministic=True); obs, _, te, tr, info = env.step(int(a))
            if info["crashed"]: break
            if tuple(int(v) for v in env.agent_pos) == (0, 0): got = True; break
        ok.append(got)
    return float(np.mean(ok))
rhos = [X.train_rho(G, s, steps) for s in (900, 901, 902, 903, 904)]
for m in (1.1, 1.5, 2.0, 3.0):
    r = [reach(G, x, m) for x in rhos]
    print(f"G{G} rho {steps}: margin x{m}: per seed {[round(v, 2) for v in r]}  mean {np.mean(r):.2f}", flush=True)
