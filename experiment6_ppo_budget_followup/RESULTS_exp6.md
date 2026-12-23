# Experiment 6: registered results

Plan: PREREG_exp6.md and ../bundle_exp6_exp7/PREREG_bundle.md, deposited in archive version 11 (DOI 10.5281/zenodo.25508017) before the first registered run.
PPO, dual-loop agent (B_loop), seeds 800-819, 280 agents. Analysed once; output, unedited: ../bundle_exp6_exp7/analysis/exp6.txt.
This summary was written after the results were known.

| Test (pays) | Difference in D [95% CI] | Holm p | Control (inert) | Verdict |
|---|---|---|---|---|
| E1, size 2048 (primary): trend of D over 512 to 10,240 steps | +0.629 [0.391, 0.864] | <0.0001 | +0.143, p 0.082, does not rise | SUPPORTED |
| E2, size 16 (replication): D at 500,224 minus D at 10,240 | +0.962 [0.941, 0.978] | <0.0001 | 0.000, does not rise | SUPPORTED |

The plan gives one verdict per size and no overall verdict. The NOT SUPPORTED verdict of experiment 3 part B for the dual-loop agent stands; this experiment is a separate,
later test at budgets where D had room to rise. Descriptive values (not registered) are in the output file.
