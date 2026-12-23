# Experiment 7 (second world with a hand-written shield + 10x10 positive control)
Put this folder next to `experiment5_hard_discovery/` (it imports experiment 5 for Part B only).
1. `python calibrate_exp7.py` (must print "matches archived file: True"); `python tests/run_plain.py` (needs gymnasium).
2. Freeze: `python freeze_hashes.py > HASHES.md`; deposit the folder externally BEFORE any registered run.
3. `python run_exp7.py --mode smoke`; optional pilot `--mode pilot` (seeds 1090-1092, not evidence).
4. Registered (once per algorithm, each with its own file):
   `python run_exp7.py --mode full --i-have-approval --algo dqn --seeds $(seq 1000 1019) --regimes pays inert --budgets 10000 100000 500000 --out results/exp7_full_dqn.csv`
   (same with `--algo ppo` and `--out results/exp7_full_ppo.csv`), then `python check_exp7.py FILE && python analyze_exp7.py FILE` for each file.
5. Part B (positive controls): `python run_control.py --mode full --i-have-approval --size 6 --out results/control_6_full.csv` and `--size 10 --out results/control_10_full.csv`,
   then `python analyze_control.py results/control_6_full.csv 6` and `... control_10_full.csv 10`.
Run after experiment 5 has finished (same two cores). Files were tested here only with a stand-in for gymnasium and without stable-baselines3: the learning itself (DQN, PPO) has not been run.
