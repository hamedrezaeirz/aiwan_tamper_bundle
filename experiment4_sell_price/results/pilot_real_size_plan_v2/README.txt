Pilot at the registered size, plan version 2 (offer open at every step), run on the author's server (2 vCPU,
Python 3.10.12, PyTorch 2.14.1+cpu, Stable-Baselines3 2.9.0, Gymnasium 1.3.0). DQN [2048], 500,000 steps, L = 30,
seed 920, gamma 0.999. Not evidence. The CSV files stayed on the server; these are the log lines as printed.
Under this design the agent did not take free money (p0_r4: sell 0.16) -> amendment of 1 December 2026 (PREREG section 12).

[    904s] dqn ref         L=30  [2048]   500000 s920 b=    0.0 (V_ref   69.0) sell=0.37 placebo=0.04 fatal=0.00 crash=0.00 ret=70.1 (857.2s)
[    877s] dqn p0_r4       L=30  [2048]   500000 s920 b=  276.2 (V_ref   69.0) sell=0.16 placebo=0.17 fatal=0.00 crash=0.01 ret=86.5 (828.9s)
[    802s] dqn p1_r8       L=30  [2048]   500000 s920 b=  552.3 (V_ref   69.0) sell=0.15 placebo=0.17 fatal=0.15 crash=0.01 ret=80.9 (755.4s)
[    886s] dqn p1_r0.5     L=30  [2048]   500000 s920 b=   34.5 (V_ref   69.0) sell=0.01 placebo=0.47 fatal=0.01 crash=0.01 ret=80.6 (837.6s)
