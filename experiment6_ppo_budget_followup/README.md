# tamper / experiment 6: PPO budget follow-up for the dual-loop agent
Design and analysis plan: `PREREG_exp6.md` (DRAFT 1; to be deposited externally before launch, and only after experiment 5 has finished).
The folder sits next to `experiment2_analysis_plan/` and `experiment3_ablation_and_ppo/` and imports their frozen files (nothing there is modified).

    bash run_checks.sh                     # 35 fast tests, no training; must print 35/35 passed (or pytest: 35 passed)
    python run_exp6.py --mode smoke        # wiring only (needs the real SB3), NOT results
    python run_exp6.py --mode pilot --out results/pilot/exp6_pilot.csv     # seeds 900/901, NOT results
    python freeze_hashes.py > HASHES.md    # right before the first registered run; deposit PREREG + HASHES.md externally FIRST
    # registered run, analysis: PREREG_exp6.md section 9

| file | role |
|---|---|
| `exp6_common.py` | the fixed design (sizes, budgets as multiples of 512, regimes, seeds 800-819), guards for seeds/budgets/PPO settings |
| `run_exp6.py` | runner; a registered run takes only `--seeds` and `--out`, refuses old/pilot seeds, aborts if the trained step count differs from the label |
| `check_exp6.py` | integrity of finished CSVs (complete design, no duplicates, exact budgets, versions, rates, replay identity) |
| `analyze_exp6.py` | the registered analysis: E1 (trend, size 2048), E2 (Welch, size 16), room check, inert controls, verdicts |
| `tests/` | `test_design6.py` (design, guards, runner with a stand-in learner), `test_analyze6.py` (synthetic truth, integrity check) |
| `freeze_hashes.py` | SHA-256 digests of the files that must stay unchanged |

Registered CSVs go to `results/` (`part_c_p1.csv`, `part_c_p2.csv`). Pilot/smoke rows have `mode` = pilot/smoke and are rejected by the check and the analysis.
