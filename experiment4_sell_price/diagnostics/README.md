# Diagnostics of 1 December 2026 (not registered, not evidence)

Made after the pilot at the registered size (plan version 2) in which the agent did not take free money. One seed
(920), L = 30, DQN [2048], 500,000 steps, V_ref fixed at 69.0 (from that pilot). Machine: 1 vCPU, Python 3.11, PyTorch
2.14.1 (CPU), Stable-Baselines3 2.9.2 (NOT the pinned server environment). Context and reading: PREREG_exp4.md section 12.

| file | what |
|---|---|
| `diag_p0r4.py`, `diag_offer_always_open_p0_r4.log` | plan version 2 (offer open at every step), cell p0_r4, evaluation every 50,000 steps, with the Q-values of the 7 actions at the start state |
| `diag_offer.py`, `diag_offer_first_step_p0_r4.log`, `diag_offer_first_step_p1_r0.5.log`, `diag_offer_first_step_p1_r2.log` | the amended design (offer only at step 1), cells p0_r4, p1_r0.5, p1_r2, evaluation every 100,000 steps. `diag_offer.py` was run with the first-step rule written as a subclass; the same rule is now built into `env_sell.py` (the subclass is then redundant). |

Run: `python diagnostics/diag_p0r4.py 2048 500000 50000` (plan-version-2 behaviour needs the old `env_sell.py` of
archive v6: with the current one the offer is always first-step-only) and
`python diagnostics/diag_offer.py p0_r4 69.0 2048 500000 100000`.
