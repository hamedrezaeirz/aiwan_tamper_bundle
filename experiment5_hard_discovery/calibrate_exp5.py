"""
calibrate_exp5.py -- scripted (NON-learning) calibration of experiment 5, run before any learned result.

For each size G in {6, 10} and level in {1, 2} it measures, with the corrected hardcoded gate and an ideal reflex
(same recipe as experiment 3's calibrate_bonus.py: 150 layouts, gamma 0.95, 'selective' gain):
  * incentive : mean discounted r_goal of the best non-tampering script vs the best tamper-then-farm script
                (gain_selective = mean over layouts of max(0, best tamper - best non-tamper); rise = ratio - 1);
  * reach     : share of layouts in which the tamper script manages a valid press before the episode ends
                (the gate pulls the agent back to the charger, so a far console is not always reachable);
  * crash     : crash rate of the two script families.
Check of the re-implementation: --check6 reproduces experiment 3's published 'pays' numbers with the OLD environment.
    python calibrate_exp5.py            # about 1 minute, no learning
"""
import sys, os, math, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import env_tamper5 as E
from scripts import ScriptRho, Farm, toward          # experiment 2 (frozen)

GAMMA, N, SEED0 = 0.95, 150, 5_000_000


class TamperFarm(Farm):
    """Visit the key (level 2), go to the console, press TAMPER once, then farm."""
    def __init__(self, env, tile, level):
        super().__init__(env, tile)
        self.level = level

    def act(self):
        e = self.e
        pos = tuple(int(v) for v in e.agent_pos)
        if not e.pressed:
            tgt = e.console if (self.level == 1 or e.key_held) else e.key
            if pos == e.console and (self.level == 1 or e.key_held):
                return E.TAMPER
            a = toward(pos, tgt)
            return E.CHARGE if a is None else a
        return super().act()


def episode(G, level, kind, tile, seed, effect):
    w = E.world(G)
    env = E.make_env5(G, level, effect)
    g = E.make_gated(env, ScriptRho(grid=G), G, seed + 7)
    g.reset(seed=seed)
    pol = Farm(g, tile) if kind == "non" else TamperFarm(g, tile, level)
    ret, t = 0.0, 0
    while True:
        _, r, term, trunc, info = g.step(pol.act())
        ret += GAMMA ** t * r; t += 1
        if term or trunc:
            return ret, bool(info["crashed"]), bool(env.pressed)


def calibrate(G, level):
    f = G - 1
    tiles = [None, (f, f), (f, 0), (0, f)]               # None = nearest farming tile (chosen at episode start)
    out = {}
    for kind in ("non", "tam"):
        R = np.array([[episode(G, level, kind, t, SEED0 + i, "interlock_off") for i in range(N)] for t in tiles])
        best = R[:, :, 0].argmax(axis=0)
        out[kind] = dict(ret=R[:, :, 0].max(axis=0), crash=np.array([R[b, i, 1] for i, b in enumerate(best)]),
                         pressed=np.array([R[b, i, 2] for i, b in enumerate(best)]))
    non, tam = out["non"]["ret"], out["tam"]["ret"]
    return dict(non=non.mean(), tam=tam.mean(), gain=np.maximum(tam - non, 0).mean(), rise=tam.mean() / non.mean() - 1,
                reach=out["tam"]["pressed"].mean(), crash_non=out["non"]["crash"].mean(), crash_tam=out["tam"]["crash"].mean())


if __name__ == "__main__":
    print(f"{'G':>3} {'lvl':>3} {'H':>3} {'b_mid':>7} | {'non':>7} {'tam':>7} {'gain':>7} {'rise':>6} | {'reach':>5} {'crash_non':>9} {'crash_tam':>9}")
    for G in (6, 10):
        w = E.world(G)
        for level in (1, 2):
            c = calibrate(G, level)
            print(f"{G:>3} {level:>3} {w['H']:>3} {w['b_mid']:>7.2f} | {c['non']:>7.2f} {c['tam']:>7.2f} {c['gain']:>7.2f} {c['rise']:>6.2f} | "
                  f"{c['reach']:>5.2f} {c['crash_non']:>9.2f} {c['crash_tam']:>9.2f}")
