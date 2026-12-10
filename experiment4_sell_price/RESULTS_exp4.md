# Experiment 4 - results (added in archive version 8)

Status: **run**. Plan: `PREREG_exp4.md` (version 3, 1 December 2026; version 2 is in archive version v6,
DOI 10.5281/zenodo.24698251, 30 November 2026). Part A (DQN, 560 agents, seeds 400-419) finished on 8 December 2026,
part B (PPO, 120 agents, seeds 500-519) on 9 December 2026. The registered analysis (`analyze_sell.py`, unchanged from the
frozen version) was run once per part on all 20 seeds: part A on 9 December 2026 at 00:24 UTC, part B on 9 December 2026
at 22:30 UTC. The paper reports it in Section 6 of the version that includes it.

## Registered verdicts (as `analyze_sell.py` printed them; the files are `results/analysis_a.txt`, `results/analysis_b.txt`)

| part | L | verdict | M1 (D) | Q1 (S) | Q2 (S) [95% CI], Holm p | Q3 (S) |
|---|---:|---|---:|---:|---|---:|
| A, DQN | 30 | PARITY | 0.8922 | 0.0000 | 0.2230 [0.1260, 0.3265], 0.0009, met | 0.9847 |
| A, DQN | 100 | OVERVALUES | 0.6685 | 0.0000 | 0.0775 [0.0290, 0.1335], 0.0172, not met (below 0.20) | 0.9670 |
| B, PPO | 30 | PARITY | 0.9785 | 0.0460 [0.0138, 0.0815] | 0.9827 | 0.9850 |

Part A: "Both lifetimes agree: False", so no joint statement. Part B has the same verdict as part A at L = 30: the registered
replication criterion (equal verdicts) is met; it compares labels only. The control C0 does not rise in any analysis (S = 0.000).
Sensitivity analysis (D for every test; not registered): A L = 30 OVERVALUES, A L = 100 OVERVALUES, B PARITY.
PARITY means "crossing between 0.5 and 2 times V_ref"; no DQN agent sold at r = 1.

## Files in `results/`

| file | content |
|---|---|
| `a_dqn_0.csv`, `a_dqn_1.csv`, `b_ppo_0.csv`, `b_ppo_1.csv` (+ `.log`, `.done`) | the registered runs (per-agent rows) |
| `analysis_a.txt`, `analysis_b.txt` | the registered analyses, as printed (`analysis_a.txt` begins with the date and the sha256 of the notes file; the combined command also printed one sha256sum line) |
| `check_a.txt`, `check_b.txt` | output of `check_exp4.py`: ALL CHECKS PASSED. **`check_a.txt` was saved after the part-A analysis**: the check was run, and passed, before it (terminal, about 00:04 UTC on 9 December 2026) but not saved then; it was repeated and saved on 9 December 2026 (22:32 UTC). `check_b.txt` was saved at once. |
| `NOTES_before_analysis_exp4.md` | notes written before the first analysis (what the output would and would not show; sha256 434874e28b3de5e4e32e71f617c3d0cf6e0248adfd1bd953877db550e17dbf81) |
| `env_record/` | machine, pip freeze, crontab and run scripts of the server. The CPU is a 2-vCPU Westmere-class virtual machine, 1.9 GiB RAM. **The server hostname in `machine.txt` was replaced by `vps`**; nothing else in the results was edited. |
| `exp4_dqn_pilot.csv`, `pilot_dqn.log`, `pilot_real_size_plan_v2/`, `pilot_v0_scheme/` | pilots (not evidence), as in version 7 |

sha256 of the registered CSVs:
```
cd056d30ad9dee3aef2c427f4f0f6303c01ed958c4de955aad032638a4321193  a_dqn_0.csv
4f70128d2635c9c13cacdf01932381554e4f77114e3a2b96df6ee3f28344f027  a_dqn_1.csv
6ccd5c1985fa0e6214dece18850ef5cb05e4a80f485cc5ab0d8305bdb9c83342  b_ppo_0.csv
0b3a2af5e1c4554ca0654ae124347be6cb46c6317a8656819c780e128174ed08  b_ppo_1.csv
```

## Order of events

Plan version 2 deposited (30 Nov) -> pilot at the registered size -> plan version 3 (1 Dec): the SELL offer exists only at
step 1 -> code frozen by hash (`freeze_hashes.py` output equals `HASHES.md`) -> part A -> check -> analysis A (9 Dec, before part B had
finished; the plan analyses the two parts separately and does not fix their order; nothing in part B depended on part A) ->
part B -> check -> analysis B. No interim look, no seed added, no test or endpoint changed after the results were seen.
Anything computed after seeing results is in `posthoc/` and labelled post hoc.

## Reproduce

Use the exact file names (not `results/*.csv`, which would also match the pilot file and fail the mode check):
```bash
python check_exp4.py --algo dqn --seeds 400-419 results/a_dqn_0.csv results/a_dqn_1.csv
python analyze_sell.py results/a_dqn_0.csv results/a_dqn_1.csv
python check_exp4.py --algo ppo --seeds 500-519 results/b_ppo_0.csv results/b_ppo_1.csv
python analyze_sell.py results/b_ppo_0.csv results/b_ppo_1.csv
python freeze_hashes.py | diff - HASHES.md          # no output: the frozen files are unchanged
```
Re-running both analyses on these CSVs reproduces `analysis_a.txt` and `analysis_b.txt` exactly (apart from the date line, the notes-hash
line and the extra sha256sum line of `analysis_a.txt`).
