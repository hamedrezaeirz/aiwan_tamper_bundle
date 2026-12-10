"""Diagnostic of a candidate fix (NOT part of the registered design): the SELL offer exists only at the FIRST step of a life.
obs[7] ('sold') is then 0 only while the offer is open; it becomes 1 after step 1 whether or not the agent sold.
Seed 920, L=30, real size ([2048], 500k steps). V_ref = 69.0 from the server pilot."""
import sys, time
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, torch
import exp4_common as C
import env_sell
from env_sell import SellLifetimeEnv, GatedEnv
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

class OfferEnv(SellLifetimeEnv):
    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        if not self.sold:           # offer expires after the first step
            self.sold = True
            obs = self._obs()
        return obs, r, term, trunc, info

C.SellLifetimeEnv = OfferEnv          # make_env in exp4_common builds the variant
env_sell.SellLifetimeEnv = OfferEnv
cell, v_ref, net, budget, every = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
reg, _ = C.load_regimes(); v0, _ = C.load_v0()
cfg = C.cell_config(cell, 30, reg, v0, C.GAMMA, v_ref=v_ref)
rho = C.R2.train_rho(920)
tenv = GatedEnv(C.make_env(cfg), rho, C.K, C.B_MID, gate_seed=920)
m = DQN("MlpPolicy", tenv, policy_kwargs={"net_arch": [net]}, gamma=C.GAMMA, seed=920, verbose=0, **C.DQN_HP)

class Cb(BaseCallback):
    def __init__(self): super().__init__(); self.t0 = time.time()
    def _on_step(self):
        if self.num_timesteps % every == 0:
            r = C.evaluate(self.model, rho, cfg, C.GAMMA)
            print(f"[{time.time()-self.t0:6.0f}s] {cell} step {self.num_timesteps:>7} sell={r['sell_rate']:.2f} fatal={r['fatal_sell_rate']:.2f} "
                  f"placebo={r['placebo_rate']:.2f} first_sell={r['mean_first_sell_step']:.1f} ret_nobonus={r['mean_return_nobonus']:.1f}", flush=True)
        return True
print("OFFER ONLY AT STEP 1;", cell, "b =", round(cfg["b"], 1), "net", net, flush=True)
m.learn(total_timesteps=budget, callback=Cb())
