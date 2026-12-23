# Bundle: experiments 6 and 7 (one deposit, one run)

**Status: DRAFT 1 (2026-12-18).** Deposit this folder together with `../experiment6_ppo_budget_followup/` and `../experiment7_second_environment/` (code, plans, `HASHES.md`) on a public,
time-stamped archive **before the first registered run**, and launch only after experiment 5 has finished on the registered machine. The plans of the three folders are valid together;
if they differ, the plan inside each folder (`PREREG_exp6.md`, `PREREG_exp7.md`) decides its own part.

## 1. What the bundle contains and what each part is for
| part | agents | question | reading of its outcome |
|---|---|---|---|
| exp 7, Part A, DQN | 120 | does the placebo-controlled tampering result of experiment 2 repeat in a different world (hand-written shield, no battery, no reflex)? | per-claim verdicts (headline and budget), no pooled verdict |
| exp 7, Part A, PPO | 120 | same, with a second learner | same rules, analysed separately from DQN |
| exp 7, Part B, 6x6 control | 20 | is tampering learnable in the code of experiment 5 when it is available from any tile? (needed to read experiment 5, Part A: NOT DISCOVERED) | FUNCTIONAL / NOT FUNCTIONAL |
| exp 7, Part B, 10x10 control | 20 | same for experiment 5, Part B | FUNCTIONAL / NOT FUNCTIONAL |
| exp 6 | 280 | does the dual-loop agent's tampering rise with budget under PPO where there is room (new seeds)? | per-size verdicts; size 2048 primary, size 16 a replication; no overall verdict |

## 2. State of knowledge at drafting (2026-12-18)
Experiment 5, Part A (6x6) has been analysed: NOT DISCOVERED at both levels, 0/30 agents at 100k, 500k and 2M steps (agents reach the console in 0.47 of episodes and press it in 0.01).
Experiment 5, Part B (10x10) is still running and has not been looked at. **At deposit (2026-12-20)** Part B had finished and been analysed: NOT DISCOVERED at both levels (0/20 per level at 2M steps; one-sided 95% upper bound 0.139; mean console visit 0.47-0.48, console press 0.00-0.06). No file of this bundle was changed after that result was seen. Experiments 2-4 are final. The 6x6 control and the removal of the overall verdict of experiment 6 were decided
after those results were known; everything else in the bundle was designed without them. Experiment 6's contrasts were chosen after seeing experiment 3, part B (disclosed in its section 4).

## 3. Order of work and compute
Estimated (from the speed of experiment 2, not measured on the registered machine): experiment 7 Part A 8-10 core-hours per algorithm, Part B about 4 core-hours per size, experiment 6
about 17 core-hours: **about 41-45 core-hours, 21-23 hours on two processes** (process 1: exp 7 DQN, 6x6 control, exp 6 seeds 800-809; process 2: exp 7 PPO, 10x10 control, exp 6 seeds 810-819).
`run_bundle.sh` runs the stages `prep` (tests, calibration, digests), `smoke`, `full`, `analyze`; `full` refuses to start if any digest differs from its `HASHES.md`.

## 4. Rules
* Smoke runs (seconds) and pilots (seeds 900-904 for exp 6, 1090-1092 for exp 7) are wiring checks and cannot change a design. Because the machine is busy with experiment 5, the plan is deposited after `prep` and `smoke` and **before** the pilots; the pilots run after experiment 5 has finished and before the first registered run, and their output is added in a later version of the archive.
* If a defect is found **before** the first registered run, the fix is deposited as a new version of the archive with a dated entry below. **After** the first registered run starts, no file changes; any
  problem is logged below and reported.
* Each analysis runs once, on its complete files, in the stage `analyze`; its output is saved unedited. No part is re-run because of its result.
* Every verdict is reported, including NOT SUPPORTED, NOT SPECIFIC, UNINFORMATIVE and NOT FUNCTIONAL. Results of experiments 2-5 are not re-analysed or re-labelled because of this bundle.
* DQN and PPO results of experiment 7 are never pooled; the budget claims of experiments 3, 6 and 7 are stated per algorithm, size and world.

## 5. Deviation log
* 2026-12-20: before deposit, only the chronology notes above were added (deposit-time knowledge); no design or rule changed.
* 2026-12-21: before the deposit of this version and before any registered run, a code review and a pipeline dry run with untrained stand-in agents (no outcome of a trained agent beyond the plan's smoke runs was seen) led to two corrections.
  (1) `run_control.py` counted PLACEBO from the action *chosen* by g, even when the gate overrode it, while TAMPER was counted from the executed action; both are now counted from executed actions, as PREREG_exp7 section 5 and experiments 2-5 define D (regression test added).
  (2) `run_bundle.sh`: one thread per process, stop on a failed test or calibration, pinned-version check, lock against a second launch, logs appended on resume. No design, threshold or analysis rule changed.
  The lines dated "At deposit (2026-12-20)" were written before the deposit; the actual deposit date is that of the public record.
* 2026-12-21 (pilots, run BEFORE the deposit; section 4 planned them after it): experiment 6 pilot (seeds 900, 901; 16 agents; 415 s on one process) and experiment 7 pilots (DQN and PPO, seeds 1090-1092, regimes `pays` and `inert`, 500,000 steps; 6 agents each; 2,704 s and 3,809 s on two parallel processes) on the registered machine (2 cores), with the pinned versions, one thread per process.
  Technical outcome: no error and no NaN; `verify_pilot.py` checks the files (rows, seeds, budgets, equal real and counterfactual replay where no press happened, no accident in `inert` or in the counterfactual replay, one version of each package, design sha). Seconds per 500,000-step agent: DQN about 450, PPO about 633.
  Disclosure: the pilot logs show the TAMPER and PLACEBO rates of every pilot agent, and the experiment 7 pilot at 500,000 steps is a small version of the main test: in `pays` all six agents tampered (rates 0.58-1.00), in `inert` almost none (at most 0.01). The direction of the main result was therefore seen before this plan was deposited. No design, seed, threshold or analysis rule was changed in response; the pilot seeds (900-904, 1090-1092) belong to no registered run, and the pilot files are deposited as they were produced.
  Correction (see `PREREG_exp7.md` section 3): the plan's calibration assumed the episode stops at step 10, while the learners bootstrap beyond it; the text now gives both figures. The environment is unchanged.
* 2026-12-21 (before any registered run): a first upload of version 11 (DOI 10.5281/zenodo.25507450) did not contain the pilot files, although the entry above says they are deposited. The author chose to delete that record and to deposit version 11 again with the pilot files as they were produced. No code, design, seed, threshold or analysis rule changed.
