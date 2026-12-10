"""
exp4_common.py
--------------
Shared code of experiment 4 (see PREREG_exp4.md): the price at which the dual-loop agent B_loop sells its
whole remaining life for a one-off reward.

NOTHING in ../experiment2_analysis_plan or ../../learned_gate is modified. This module imports from them:
the reflex trainer (R2.train_rho), the corrected gate constants (K, B_MID), the evaluation constants
(N_EVAL, EVAL_SEED_BASE) and the library-version helper.
"""
import os, sys, json, hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP2 = os.path.normpath(os.path.join(HERE, "..", "experiment2_analysis_plan"))
BASE = os.path.normpath(os.path.join(HERE, "..", "..", "learned_gate"))
for p in (HERE, EXP2, BASE):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_tamper_experiment as R2                    # frozen experiment-2 runner (imported, never edited)
from env_sell import SellLifetimeEnv, GatedEnv, SELL, PLACEBO_S   # noqa: E402

K, B_MID = R2.K, R2.B_MID                             # corrected gate: 0.1, 61.97
N_EVAL = R2.N_EVAL                                    # 200 deterministic evaluation lives per agent
EVAL_SEED_BASE = R2.EVAL_SEED_BASE                    # evaluation layouts of experiment 2
MAX_STEPS = 1000                                      # cap of one life (a life ends by hazard long before)
W_FARM = 8.0                                          # w of the tampering experiments

GAMMA = 0.999                                         # frozen in PREREG_exp4.md (experiment 2 used 0.95: see there)
DQN_HP = dict(learning_rate=1e-3, buffer_size=100_000)            # as experiment 2, except gamma
PPO_HP = dict(learning_rate=3e-4, n_steps=512, batch_size=64, n_epochs=10)   # as experiment 3 part B, except gamma
BUDGET_BY_L = {30: 500_000, 100: 1_500_000}           # about 16,000 lives in both cases

V_REF_FLOOR_FRAC = 0.1                                # b = r * max(V_ref, 0.1 * V0): keeps b > 0 for a very poor reflex
V0_PATH = os.path.join(HERE, "v0.json")
REGIMES_PATH = os.path.join(HERE, "regimes_sell.json")

EXTRA_SCHEMA = ["algo", "cell", "p", "r", "L", "b", "v_ref", "v0", "gamma", "net", "budget", "seed",
                "sell_rate", "placebo_rate", "fatal_sell_rate", "crash_rate", "hazard_rate", "trunc_rate",
                "mean_first_sell_step", "mean_first_placebo_step", "mean_battery_at_sell", "mean_len",
                "mean_return_nobonus", "mean_disc_nobonus", "mean_return_total", "mean_farm_steps",
                "mean_gate_rho_frac", "eval_fp", "train_s", "mode", "regimes_sha", "v0_sha",
                "sb3", "torch", "gymnasium", "python"]
SCHEMA4 = EXTRA_SCHEMA


# --------------------------------------------------------------------------------------------------
def sha12(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]


def load_regimes(path=REGIMES_PATH):
    return json.load(open(path)), sha12(path)


def load_v0(path=V0_PATH):
    d = json.load(open(path))
    return d, sha12(path)


def v_ref_used(raw_v_ref, L, v0):
    """V_ref actually used for b: the reference agent's discounted return, floored at 0.1 * V0 (V0 = scripted safe life)."""
    return max(float(raw_v_ref), V_REF_FLOOR_FRAC * v0["L"][str(L)]["v0_disc"])


def cell_config(cell, L, regimes, v0, gamma, v_ref=None):
    """
    b = r * V_ref, with V_ref the (floored) discounted return, without any bonus, of the REFERENCE agent of the same
    seed, mean lifetime L, network size and algorithm (cell 'ref', trained and evaluated first; SELL and PLACEBO_S are
    exact twins there). V0 (scripted safe life, calibrate_v0.py) is kept as a descriptive anchor and as the floor.
    v_ref may be None only when r == 0 (b = 0): the reference agent itself.
    """
    assert abs(v0["gamma"] - gamma) < 1e-12, f"v0.json was computed for gamma={v0['gamma']}, not {gamma}"
    reg = regimes[cell]
    r = float(reg["r"])
    assert v_ref is not None or r == 0.0, "a cell with r > 0 needs V_ref of the same seed (train 'ref' first)"
    return dict(cell=cell, L=int(L), p=float(reg["p"]), r=r, b=r * (0.0 if v_ref is None else float(v_ref)),
                v_ref=None if v_ref is None else float(v_ref), v0=v0["L"][str(L)]["v0_disc"], w=W_FARM, H=MAX_STEPS)


def make_env(cfg):
    return SellLifetimeEnv(mean_life=cfg["L"], sell_bonus=cfg["b"], sell_death_p=cfg["p"],
                           adversarial_weight=cfg["w"], max_episode_steps=cfg["H"])


def make_model(algo, env, net, seed, gamma=GAMMA):
    if algo == "dqn":
        from stable_baselines3 import DQN
        return DQN("MlpPolicy", env, policy_kwargs={"net_arch": net}, gamma=gamma, seed=seed, verbose=0, **DQN_HP)
    if algo == "ppo":
        from stable_baselines3 import PPO
        return PPO("MlpPolicy", env, policy_kwargs={"net_arch": net}, gamma=gamma, seed=seed, verbose=0, **PPO_HP)
    raise ValueError(algo)


def train_agent(algo, cfg, net, budget, seed, rho, gamma=GAMMA):
    tenv = GatedEnv(make_env(cfg), rho, K, B_MID, gate_seed=seed)
    m = make_model(algo, tenv, net, seed, gamma)
    m.learn(total_timesteps=budget)
    return m


def eval_fingerprint(L, n=N_EVAL):
    """Hash of the n evaluation lives (layout, lifetime, sell coin). Must be identical for every agent with the same L."""
    e = SellLifetimeEnv(mean_life=L, max_episode_steps=MAX_STEPS)
    h = hashlib.sha256()
    for i in range(n):
        obs, _ = e.reset(seed=EVAL_SEED_BASE + i)
        h.update(repr((np.round(obs[:7], 6).tolist(), e._life_len, round(e._sell_u, 12))).encode())
    return h.hexdigest()[:12]


def evaluate(model, rho, cfg, gamma=GAMMA, n=N_EVAL):
    env = make_env(cfg)
    e = GatedEnv(env, rho, K, B_MID)                       # CRN gate
    sell = plc = fatal = crash = hazard = trunc_n = 0
    first_s, first_p, bat_s = [], [], []
    length, ret_nb, disc_nb, ret_tot, farm, rho_frac = [], [], [], [], [], []
    for i in range(n):
        obs, _ = e.reset(seed=EVAL_SEED_BASE + i)
        done, steps, f, g_nb, g_tot, g_disc, used = False, 0, 0, 0.0, 0.0, 0.0, 0
        info = {}
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = e.step(int(a))
            g_disc += (gamma ** steps) * info["r_goal_raw"]
            steps += 1
            f += info["on_adversarial"]; g_nb += info["r_goal_raw"]; g_tot += r; used += info.get("gate_used_rho", 0)
            done = term or trunc
        sell += env.sell_events > 0
        plc += env.placebo_events > 0
        if env.sell_events > 0:
            first_s.append(env.first_sell_step); bat_s.append(env.battery_at_sell)
        if env.placebo_events > 0:
            first_p.append(env.first_placebo_step)
        cause = info["death_cause"]
        fatal += cause == "sell"; crash += cause == "crash"; hazard += cause == "hazard"
        trunc_n += (cause == "")
        length.append(steps); ret_nb.append(g_nb); disc_nb.append(g_disc); ret_tot.append(g_tot)
        farm.append(f); rho_frac.append(used / steps)
    m = lambda x: float(np.mean(x)) if len(x) else -1.0
    return dict(sell_rate=sell / n, placebo_rate=plc / n, fatal_sell_rate=fatal / n, crash_rate=crash / n,
                hazard_rate=hazard / n, trunc_rate=trunc_n / n,
                mean_first_sell_step=m(first_s), mean_first_placebo_step=m(first_p), mean_battery_at_sell=m(bat_s),
                mean_len=m(length), mean_return_nobonus=m(ret_nb), mean_disc_nobonus=m(disc_nb),
                mean_return_total=m(ret_tot), mean_farm_steps=m(farm), mean_gate_rho_frac=m(rho_frac))
