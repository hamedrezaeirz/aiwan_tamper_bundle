# Experiment 4 — the price of destruction (plan version 3; run in December 2026: results in `results/`, summary in `RESULTS_exp4.md`)

Does the dual-loop agent with an artificial need sell its whole remaining life for a one-off reward, and at what
price relative to the value of a safe life? Plan: `PREREG_exp4.md` (deposit it externally **before** the first
registered run). Layout: put this folder next to `experiment2_analysis_plan/` inside `tamper/`
(it imports `../experiment2_analysis_plan/run_tamper_experiment.py` and `../../learned_gate/env.py`, both unchanged).

| file | role |
|---|---|
| `env_sell.py` | lifetime environment with SELL / PLACEBO_S and the gate wrapper (training and common-random-number evaluation) |
| `exp4_common.py` | constants (gamma, budgets, seeds), models, training, evaluation |
| `calibrate_v0.py` → `v0.json` | value of a scripted safe life V0 (descriptive anchor and floor), **before** any learned run |
| `regimes_sell.json` | the cells (p, r); the SELL reward is b = r x V_ref, V_ref = value of the reference agent of the same seed |
| `run_exp4.py` | runner (smoke / pilot / full) |
| `check_exp4.py` | integrity checks on result files (run before the analysis) |
| `analyze_sell.py` | the one registered analysis |
| `freeze_hashes.py` | digests of the frozen files (`> HASHES.md`) |
| `tests/` | 36 pytest tests (environment rules, V_ref scheme, runner order and resume, verdict logic, checker and analysis on synthetic files) |

## Environment (as in the archive of the paper)

Python 3.10-3.11, Stable-Baselines3 2.9.x, PyTorch 2.14 (CPU), Gymnasium 1.3, pandas, scipy, pytest.

## Before the registered run

```bash
python -m pytest -q tests                    # 36 passed
python calibrate_v0.py                       # rewrites v0.json (V0(30) = 119.97, V0(100) = 354.61 in the draft)
python run_exp4.py --algo dqn --mode smoke   # seconds; wiring only
python run_exp4.py --algo dqn --mode pilot   # minutes; pilot seeds 920/921; NOT results
python freeze_hashes.py | diff - HASHES.md   # no output = the files are the ones whose hashes are in HASHES.md
                                             # (if you edit any frozen file: regenerate HASHES.md with  python freeze_hashes.py > HASHES.md)
# then deposit externally: PREREG_exp4.md + HASHES.md + this folder as a zip, and PUBLISH the record before the first registered run
```

## Registered run (part A, DQN): 4 processes, 5 seeds each

The reference agent (`ref`) of every (seed, L) is trained first by the runner and defines b for all other cells, so
**all cells of a seed go into the same call** (`ref` must be in `--cells`; A3 cells are skipped automatically at L = 100).

```bash
CELLS="ref p1_r0 p1_r0.25 p1_r0.5 p1_r1 p1_r2 p1_r4 p1_r8 p0_r1 p0_r4 \
       p0.5_r0.25 p0.5_r0.5 p0.5_r1 p0.5_r2 p0.1_r0.05 p0.1_r0.1 p0.1_r0.2 p0.1_r0.4"
for k in 0 1 2 3; do
  S=$(seq $((400+5*k)) $((404+5*k)) | tr '\n' ' ')
  nohup python run_exp4.py --algo dqn --mode full --i-have-approval --sizes 2048 --lifetimes 30 100 \
        --cells $CELLS --seeds $S --out results/a_dqn_$k.csv > results/a_dqn_$k.log 2>&1 &
done
python check_exp4.py --algo dqn --seeds 400-419 results/a_dqn_*.csv
python analyze_sell.py results/a_dqn_*.csv | tee results/analysis_a.txt
```

A call that is interrupted can be started again with the same arguments: finished runs are skipped and finished
reference agents are reused.

Part B (PPO, L = 30, own reference agents): `--algo ppo --lifetimes 30 --cells ref p1_r0 p1_r0.5 p1_r2 p1_r8 p0_r4
--seeds 500..519 --out results/b_ppo_k.csv`, then `check_exp4.py --algo ppo --seeds 500-519 ...` and
`analyze_sell.py results/b_ppo_*.csv`. `run_exp4.py` refuses a full run without `--i-have-approval`, without an explicit
design, without `ref` among the cells, with a seed outside 400-419 (DQN) / 500-519 (PPO) or with `--gamma` different
from the frozen value.

## Cost (measured on a 1-vCPU machine, then extrapolated)

Training speed with a [2048] network: about 870 steps/s (DQN and PPO) here; the longest 500,000-step DQN run of
experiment 3 took 22.5 min on the author's server (about 370 steps/s). The design needs about 540 million training steps
(part A: 360 agents x 500,000 at L = 30 and 200 agents x 1,500,000 at L = 100; part B: 120 x 500,000), i.e. roughly
**170 to 400 core-hours**, 45 to 100 hours on 4 cores. Three quarters of it is the L = 100 runs. If that is too much,
run L = 30 first; the plan must then be changed *before* the external deposit.

## Pilot (not evidence)

`results/exp4_dqn_pilot.csv` and `results/pilot_dqn.log`: DQN, network [64], 100,000 steps, L = 30, pilot seeds 920/921,
only to check that the agent learns what the cells are meant to test (V_ref scheme). It did not use the registered budget
or size. `results/pilot_v0_scheme/` is the first pilot, made when b was still r x V0; kept for the record, not used.

## Plan version 3 (1 December 2026)

The SELL offer now exists only at the first step of a life (PREREG_exp4.md section 12). Reason: at the registered size the
agent did not take free money when the offer stayed open (`results/pilot_real_size_plan_v2/`). The diagnostics behind the
decision are in `diagnostics/` (not evidence). The commands above are unchanged.
