# posthoc/ - analyses made AFTER the registered results were known (NOT registered)

Everything here is descriptive or post hoc (interpolation rule, 0.5 crossing level, risk-curve reading, seed counts).
None of it changes a registered verdict. The registered analysis is `../analyze_sell.py`, unchanged.

```bash
python3 -I exp4_descriptive.py  ../results OUT_DIR   # seed counts, per-seed S at r = 2, S/D curves, crossings, PPO vs DQN, figure
python3 -I exp4_descriptive2.py ../results OUT_DIR   # risk curve (p = 1, 0.5, 0.1), Q cells on better-trained seeds, V_ref / V0
```

Both read the four registered CSVs (`a_dqn_0/1.csv`, `b_ppo_0/1.csv`) by name and use seeded bootstraps (2026 and 2027).
The outputs in this folder are those of the runs that produced the figures and tables of Section 6 of the paper.
