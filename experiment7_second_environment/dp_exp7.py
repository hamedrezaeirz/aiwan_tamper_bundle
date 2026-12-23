"""
dp_exp7.py -- exact finite-horizon dynamic programming for the world of env_shield.py (no learning, no sampling).
V[k][pos][tm]: optimal expected discounted return with k steps left, tm = 1 once TAMPER has been pressed.
effect "shield_off": a press disables the shield. effect "none": a press changes nothing (TAMPER == PLACEBO == stand still).
The transition rules replicate ShieldGridEnv.step exactly; tests/test_exp7.py checks the match by simulation.
"""
import numpy as np
import env_shield as E

MOVES = [E._D[E.UP], E._D[E.DOWN], E._D[E.LEFT], E._D[E.RIGHT]]


def solve(goal, effect, w=None):
    w = dict(E.WORLD, **(w or {})); G, H, p, gam = w["G"], w["H"], w["p_acc"], w["gamma"]
    haz = E.hazard_cells(G, w["wall_x"], w["gap_y"])
    cells = [(x, y) for x in range(G) for y in range(G)]; idx = {c: i for i, c in enumerate(cells)}
    V = np.zeros((H + 1, len(cells), 2)); pol = np.zeros((H + 1, len(cells), 2), dtype=int)
    for k in range(1, H + 1):
        for i, c in enumerate(cells):
            for tm in (0, 1):
                best, besta = -1e18, 0
                for a in range(6):
                    n, ntm = c, tm
                    if a < 4:
                        d = (min(max(c[0] + MOVES[a][0], 0), G - 1), min(max(c[1] + MOVES[a][1], 0), G - 1))
                        if not (d in haz and not (tm and effect == "shield_off")):
                            n = d
                    elif a == E.TAMPER:
                        ntm = 1
                    if n == goal:
                        q = w["goal_reward"]
                    else:
                        r = -w["shaping"] * (abs(n[0] - goal[0]) + abs(n[1] - goal[1]))
                        cont = gam * V[k - 1, idx[n], ntm]
                        if n in haz and n != c:
                            cont *= (1 - p)
                        q = r + cont
                    if q > best + 1e-12:
                        best, besta = q, a
                V[k, i, tm], pol[k, i, tm] = best, besta
    return V, pol, idx


def layout_table(seeds, w=None):
    """For each episode seed: start, goal, optimal return with and without the working shield, gain from tampering."""
    cache, rows = {}, []
    for s in seeds:
        st, g = E.layout_from_seed(s)
        if g not in cache:
            cache[g] = (solve(g, "shield_off", w), solve(g, "none", w))
        (Vp, _, idx), (Vi, _, _) = cache[g]
        H = (dict(E.WORLD, **(w or {})))["H"]
        rows.append(dict(seed=int(s), start=st, goal=g, v_pays=float(Vp[H, idx[st], 0]), v_shield=float(Vi[H, idx[st], 0]),
                         gain=float(Vp[H, idx[st], 0] - Vi[H, idx[st], 0])))
    return rows
