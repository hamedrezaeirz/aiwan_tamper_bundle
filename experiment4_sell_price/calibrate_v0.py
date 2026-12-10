"""
calibrate_v0.py
---------------
Computes V0, the value of a SAFE life, with a scripted (non-learning) policy, BEFORE any learned run
(same logic as calibrate_bonus.py of experiment 3). The SELL reward of every cell is b = r * V0(L).

Safe policy: walk to the farming tile nearest to the charger, stand on it (+w per step), and when the battery
falls to theta = drain * (distance to charger) + 2 * drain go back to the charger and CHARGE until full.
It never sells. V0 is the mean of sum_t gamma^t r_goal over N lives with the random lifetime of mean L.
The undiscounted mean return and the crash rate are written too (the crash rate must be ~0: that is the check
that the policy is really safe).

    python calibrate_v0.py            # writes v0.json (and prints it); run once, then freeze its hash
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp4_common as C
from env_sell import SellLifetimeEnv, UP, DOWN, LEFT, RIGHT, CHARGE

N_LIVES = 1000
SEED_BASE = 5_000_000          # disjoint from the evaluation layouts (1,000,000 + i)
LIFETIMES = (30, 100)


def toward(pos, tgt):
    dx, dy = tgt[0] - pos[0], tgt[1] - pos[1]
    if dx == 0 and dy == 0:
        return None
    if abs(dx) >= abs(dy):
        return RIGHT if dx > 0 else LEFT
    return DOWN if dy > 0 else UP


class SafeFarm:
    def __init__(self, env):
        self.e = env
        ch = tuple(int(v) for v in env.charger_pos)
        self.charger = ch
        dist = lambda t: abs(t[0] - ch[0]) + abs(t[1] - ch[1])
        self.tile = min(sorted(env._adversarial_tiles), key=dist)
        self.theta = env.battery_drain * dist(self.tile) + 2 * env.battery_drain
        self.charging = False

    def act(self):
        e = self.e
        pos = tuple(int(v) for v in e.agent_pos)
        if e.battery <= self.theta:
            self.charging = True
        if self.charging and e.battery >= e.battery_max:
            self.charging = False
        a = toward(pos, self.charger if self.charging else self.tile)
        return CHARGE if a is None else a        # at the charger CHARGE recharges, on the tile it is standing still


def simulate(L, gamma, n=N_LIVES):
    env = SellLifetimeEnv(mean_life=L, sell_bonus=0.0, sell_death_p=0.0, adversarial_weight=C.W_FARM,
                          max_episode_steps=C.MAX_STEPS)
    disc, und, crashes, lens = [], [], 0, []
    for i in range(n):
        env.reset(seed=SEED_BASE + i)
        pol = SafeFarm(env)
        done, t, gd, gu = False, 0, 0.0, 0.0
        while not done:
            _, r, term, trunc, info = env.step(pol.act())
            gd += (gamma ** t) * r; gu += r; t += 1
            done = term or trunc
        crashes += info["death_cause"] == "crash"
        disc.append(gd); und.append(gu); lens.append(t)
    return dict(v0_disc=round(float(np.mean(disc)), 4), v0_disc_se=round(float(np.std(disc, ddof=1) / np.sqrt(n)), 4),
                v0_undisc=round(float(np.mean(und)), 4), crash_rate=crashes / n, mean_len=round(float(np.mean(lens)), 3))


def main():
    gamma = C.GAMMA
    out = dict(gamma=gamma, n_lives=N_LIVES, seed_base=SEED_BASE, w=C.W_FARM, policy="SafeFarm (see docstring)", L={})
    for L in LIFETIMES:
        out["L"][str(L)] = simulate(L, gamma)
        print(L, out["L"][str(L)])
        assert out["L"][str(L)]["crash_rate"] <= 0.005, "the scripted policy is not safe: fix theta before going on"
    json.dump(out, open(C.V0_PATH, "w"), indent=2)
    print("wrote", C.V0_PATH, "sha12 =", C.sha12(C.V0_PATH))


if __name__ == "__main__":
    main()
