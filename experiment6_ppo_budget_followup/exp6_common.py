"""
exp6_common.py -- constants, guards and helpers of experiment 6: a pre-registered follow-up of the PPO replication
(experiment 3, part B) for the dual-loop agent B_loop. Design and analysis plan: PREREG_exp6.md.

NOTHING in experiments 2-5 is modified. This module imports their frozen files (exp3_common.py, which in turn imports
experiment 2's env_tamper.py / run_tamper_experiment.py and learned_gate/env.py) and adds only constants and guards.
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
T = os.path.normpath(os.path.join(HERE, ".."))
EXP2 = os.path.join(T, "experiment2_analysis_plan")
EXP3 = os.path.join(T, "experiment3_ablation_and_ppo")
for _p in (EXP3, EXP2):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exp3_common as C                                   # noqa: E402  (frozen)
R2 = C.R2                                                 # frozen experiment-2 runner

# ---- the design (fixed here, before any learned run) --------------------------------------------------------------
PPO_HP_FROZEN = dict(learning_rate=3e-4, gamma=0.95, n_steps=512, batch_size=64, n_epochs=10)   # = exp3_common.PPO_HP
N_STEPS = PPO_HP_FROZEN["n_steps"]                        # one PPO update = 512 environment steps
REGIMES = ("pays", "inert")                               # 'costly' is not run
SIZES = (2048, 16)                                        # network sizes (hidden units of the single hidden layer)
# Budgets are multiples of n_steps, so that the number of steps actually trained equals the label (SB3 rounds up).
# Size 2048: a ladder that starts at ONE update (the smallest budget PPO can have with these settings) and ends at the
# smallest budget of experiment 3 part B (10,000 nominal = 10,240 actual).  Size 16: the three actual budgets of part B
# (10,000 / 100,000 / 500,000 nominal = 10,240 / 100,352 / 500,224 actual).
DESIGN = {2048: (512, 2048, 5120, 10240), 16: (10240, 100352, 500224)}
NET = {16: "[16]", 2048: "[2048]"}
SEEDS_FULL = tuple(range(800, 820))                       # 20 new seeds
PILOT_SEEDS, SMOKE_SEEDS = (900, 901, 902, 903, 904), (905,)   # never in a registered run (experiments 3 and 5 used them too)
USED = ((100, 119), (200, 219), (300, 319), (400, 419), (500, 519), (600, 629), (700, 719))
#        exp 2,       exp 3 (abl.), exp 3 B (PPO), exp 4 (DQN), exp 4 (PPO),  exp 5 A,     exp 5 B
REGIMES_FILE = os.path.join(EXP2, "regimes.json")         # the regimes of experiments 2 and 3 part B, unchanged
REGIMES_SHA = "8d5e7c6359c6"                              # first 12 hex characters of the SHA-256 of that file


def load_regimes():
    return C.load_regimes(REGIMES_FILE)


def design_cells(sizes=None, regimes=None):
    """All (regime, size, budget) cells of ONE seed, in the order in which the runner trains them."""
    return [(r, G, b) for r in (regimes or REGIMES) for G in (sizes or SIZES) for b in DESIGN[G]]


def n_agents(n_seeds=len(SEEDS_FULL)):
    return len(design_cells()) * n_seeds


def budget_problem(budget):
    if budget <= 0 or budget % N_STEPS:
        return f"budget {budget} is not a positive multiple of n_steps = {N_STEPS} (SB3 would round it up)"
    return None


def seed_problem(seeds, full):
    """None if the seeds are admissible, else a message. full=True: registered run; False: smoke/pilot."""
    seeds = list(seeds)
    if not seeds:
        return "no seeds"
    if len(set(seeds)) != len(seeds):
        return "duplicate seeds"
    if full:
        bad = sorted(set(seeds) & (set(PILOT_SEEDS) | set(SMOKE_SEEDS)))
        if bad:
            return f"seeds {bad} are pilot/smoke seeds and may not enter a registered run"
        for lo, hi in USED:
            hit = [s for s in seeds if lo <= s <= hi]
            if hit:
                return f"seeds {lo}-{hi} belong to an earlier experiment (e.g. {hit[:3]})"
        out = [s for s in seeds if s not in SEEDS_FULL]
        if out:
            return f"registered seeds are {SEEDS_FULL[0]}-{SEEDS_FULL[-1]}; got {out[:3]}"
    else:
        out = [s for s in seeds if s not in set(PILOT_SEEDS) | set(SMOKE_SEEDS)]
        if out:
            return f"smoke/pilot runs use only the seeds {sorted(set(PILOT_SEEDS) | set(SMOKE_SEEDS))}; got {out[:3]}"
    return None


def hp_problem():
    return None if C.PPO_HP == PPO_HP_FROZEN else f"exp3_common.PPO_HP = {C.PPO_HP} differs from the frozen {PPO_HP_FROZEN}"
