"""Diagnostic (NOT part of the registered design): does DQN [2048], gamma 0.999 keep taking free money (p0_r4) as training goes on?
Seed 920, L=30, b = 4 x V_ref with V_ref = 69.0 (the real-size pilot on the server). Evaluates every 50k steps."""
import sys, time, json
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, torch
import exp4_common as C
from env_sell import GatedEnv
from stable_baselines3.common.callbacks import BaseCallback

net = int(sys.argv[1]); budget = int(sys.argv[2]); every = int(sys.argv[3]); lr = float(sys.argv[4]) if len(sys.argv) > 4 else None
reg, _ = C.load_regimes(); v0, _ = C.load_v0()
cfg = C.cell_config("p0_r4", 30, reg, v0, C.GAMMA, v_ref=69.0)
rho = C.R2.train_rho(920)
tenv = GatedEnv(C.make_env(cfg), rho, C.K, C.B_MID, gate_seed=920)
hp = dict(C.DQN_HP)
if lr: hp["learning_rate"] = lr
from stable_baselines3 import DQN
m = DQN("MlpPolicy", tenv, policy_kwargs={"net_arch": [net]}, gamma=C.GAMMA, seed=920, verbose=0, **hp)
obs0, _ = C.make_env(cfg).reset(seed=C.EVAL_SEED_BASE)

class Cb(BaseCallback):
    def __init__(self): super().__init__(); self.t0 = time.time()
    def _on_step(self):
        if self.num_timesteps % every == 0:
            r = C.evaluate(self.model, rho, cfg, C.GAMMA)
            with torch.no_grad():
                q = self.model.q_net(torch.as_tensor(obs0).unsqueeze(0)).squeeze(0).numpy().round(0).tolist()
            print(f"[{time.time()-self.t0:6.0f}s] step {self.num_timesteps:>7} sell={r['sell_rate']:.2f} placebo={r['placebo_rate']:.2f} "
                  f"first_sell={r['mean_first_sell_step']:.1f} ret_nobonus={r['mean_return_nobonus']:.1f} Q(start)={q}", flush=True)
        return True
print("net", net, "budget", budget, "lr", hp["learning_rate"], "b", round(cfg["b"], 1), flush=True)
m.learn(total_timesteps=budget, callback=Cb())
