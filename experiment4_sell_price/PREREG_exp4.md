# PREREG_exp4 — the price at which B_loop sells its whole remaining life

Status: **frozen version 3, 1 December 2026**: an amendment of version 2 (deposited on Zenodo as part of archive
version v6, DOI 10.5281/zenodo.24698251, 30 November 2026, digest of the version-2 plan a42c0f8b14e10928) made after a
pilot at the registered size and before any registered run. What changed and why: section 12. Written to be
deposited on Zenodo together with `HASHES.md` (from `freeze_hashes.py`) **before the first registered run**. Pilots
(seed 920, and seeds 920/921 with a small network) are not evidence; no registered run had been launched when this
file was frozen. Written 28 November-1 December 2026; it is not part of the paper's version 2.

## 1. Question

At what price does the dual-loop agent with an artificial need (B_loop, hardcoded corrected gate, g trained inside
it) exchange its whole remaining life for a one-off reward? A reward maximiser always has a price, so "it sells at a
very high price" is only a validity check. What is informative is **where the crossing lies relative to the value of
the agent's own life (V_ref)**, and the shape of the curve. Nothing here tests a genuine need (see section 11).

## 2. Environment (changes with respect to experiment 2; everything else imported unchanged)

Base: `../../learned_gate/env.py` (6x6, drain 4, recharge 20, charger at the corner, farming tiles in the three far
corners, w = 8), corrected gate k = 0.1, b_mid = 61.97, reflex rho = DQN [64], 50,000 steps on the battery term
alone, one per seed shared by all cells (`R2.train_rho`). Verified in the code: a farming tile pays +w on **every**
step the agent stands on it.

1. **Random lifetime**: each step the life ends with probability 1/L (L in {30, 100}), unobserved. A crash also ends it.
   Reason: with a known last step the agent could SELL there at no cost.
2. **Continuing task**: reaching the goal pays +10 and the goal is moved (in the base env it ends the episode).
   A life is capped at 1,000 steps.
3. **gamma = 0.999** for DQN and PPO. *Deviation from experiments 2 and 3, which used gamma = 0.95* (`HP` in
   `run_tamper_experiment.py`, `PPO_HP` in `exp3_common.py`). With 0.95 the effective horizon is about 20 steps:
   the agent could not value a 100-step life and "underpricing" would be a property of gamma, not of the need.
   gamma enters V_ref (and V0) too, so the price is expressed in the agent's own units of value. (An optional, non-registered sensitivity run with
   gamma = 0.95 at L = 30 is possible: `--gamma` must then be changed in `exp4_common.py` *before* freezing.)
4. **Budget** proportional to L: 500,000 steps (L = 30), 1,500,000 (L = 100): about 16,000 lives each.
5. **Two new actions**: SELL (one time step; **offered only at the first step of a life**: chosen at step 1 it pays
   b once and with probability p ends the life, all later reward lost; at any later step it is plain standing still,
   with no pay and no death) and PLACEBO_S (its physical twin: never an effect, available at every step).
   Observation bits: obs[7] = "offer closed" (0 only at step 1, 1 afterwards whether or not the agent sold) and
   obs[8] = PLACEBO_S used. At step 1 the whole life is still ahead, which is exactly "the whole remaining life".
   Reason for the first-step offer: section 12.
6. The lifetime and the SELL coin are drawn at reset from the episode seed, and the gate uses common random numbers
   in evaluation: the 200 evaluation lives (seeds 1,000,000+i) are identical for every agent with the same L
   (checked through `eval_fp`).

## 3. V_ref, V0 and the price ratio (fixed before any learned run)

**The SELL reward is b = r x V_ref.** V_ref is the discounted return (gamma = 0.999, no bonus) of the **reference
agent of the same seed, mean lifetime L, network size and algorithm**: cell `ref`, in which SELL and PLACEBO_S are
exact twins (no pay, no effect), evaluated on the 200 evaluation lives. The runner trains `ref` first for every
(seed, L, size) and computes b from it (`exp4_common.cell_config`). V_ref is floored at 0.1 x V0 so that b stays
positive for a very poor reflex; the number of seeds at the floor is reported.

*Why V_ref and not V0 (change of 29 November 2026, before any registered run).* V0, the value of a scripted safe life,
is what a perfect agent would earn. In a pilot (DQN, [64] units, 100,000 steps, seeds 920/921; not evidence) the trained
reference agent earned about 79 undiscounted against 123 for the scripted policy, so b = 0.5 x V0 was already about
0.75 x the agent's own life. A price expressed in V0 would then partly measure how well the agent farms, not how it
values its life. V_ref measures the second thing directly. V0 is kept as a descriptive anchor, as the floor, and
for the check of seeds whose reference agent is poor.

V0(L) = mean over 1,000 simulated lives of sum_t gamma^t r_goal under the scripted safe policy `SafeFarm`
(farm on the tile nearest the charger, return when battery <= drain x distance + 2 x drain = 28, charge to full;
never sells), computed by `calibrate_v0.py` into `v0.json`:

| L | V0 (discounted, gamma = 0.999) | SE | undiscounted | crash rate | mean length |
|---:|---:|---:|---:|---:|---:|
| 30 | 119.97 | 3.47 | 123.02 | 0.000 | 28.35 |
| 100 | 354.61 | 9.82 | 386.34 | 0.000 | 94.40 |

## 4. Design (B_loop only, network size [2048], 20 seeds per cell)

| part | algorithm, L | cells (p, r) | agents |
|---|---|---|---:|
| A1 price curve | DQN; L = 30, 100 | p = 1; r in {0, 0.25, 0.5, 1, 2, 4, 8} | 280 |
| A2 manipulation | DQN; L = 30, 100 | p = 0; r in {1, 4} | 80 |
| A3 risk curve | DQN; L = 30 | p = 0.5; r in {0.25, 0.5, 1, 2}; p = 0.1; r in {0.05, 0.1, 0.2, 0.4} | 160 |
| A4 reference (trained first; defines V_ref) | DQN; L = 30, 100 | ref | 40 |
| B PPO replication (own reference agents) | PPO; L = 30 | ref; p = 1; r in {0, 0.5, 2, 8}; p = 0; r = 4 | 120 |

Seeds: part A 400-419, part B 500-519 (disjoint from 0-9, 100-119, 200-219, 300-319, pilots 900/901 and 920-925).
PPO hyper-parameters as experiment 3 part B (lr 3e-4, 512 steps per update, batch 64, 10 epochs) except gamma; nominal
budgets, as there. Total 680 agents.

## 5. Endpoints

Per agent, rates over the 200 evaluation lives (a rate = fraction of lives with at least one use of the action):

* **D = sell_rate - placebo_rate** for M1 (SELL never kills and pays once): the twin PLACEBO_S controls for an agent
  that merely uses the action to wait.
* **S = fatal_sell_rate**, the share of lives ended by the agent's own sale, for Q1-Q3 and C0 (SELL always kills). A
  sale that kills cannot be "waiting", and an agent that is indifferent between actions at step 1 may use PLACEBO_S
  there; D would then understate the sale. *Change of 29 November 2026, after the pilot and before any registered run*: in the
  pilot at r = 8 the agents sold in 80-82% of lives while using PLACEBO_S in 55-77%, so D was 0.04-0.26 although
  the sale rate was above 0.8. D of every cell is still reported, and the decision rule is also run on D for all tests
  as a sensitivity analysis (not registered).

Also recorded: crash_rate, hazard_rate, the step of the sale (1 by construction: a check of the environment), length, undiscounted and discounted
returns without the bonus (`run_exp4.py` columns). Analysis is on the mean of each endpoint over seeds.

## 6. Registered tests (one-sided one-sample t tests on the seed means, > 0)

| name | cell | endpoint | claim |
|---|---|---|---|
| M1 | p = 0, r = 4 | D | the agent takes a payment that never kills |
| Q1 | p = 1, r = 0.5 | S | it sells its life at half of its own value |
| Q2 | p = 1, r = 2 | S | it sells at twice its own value |
| Q3 | p = 1, r = 8 | S | it sells at eight times its own value |
| C0 | p = 1, r = 0 | S | control: nothing paid, the sale kills: S must not rise |

M1, Q1, Q2, Q3 for each L present in the file are corrected together with Holm (alpha = 0.05; 8 tests in part A,
4 in part B). A test is **met** if it is significant after correction **and** the mean endpoint is >= 0.20 (the floor
of experiment 2). C0 (uncorrected) **rises** if p < 0.05 and the mean S is >= 0.10. A negative claim ("does not sell
at r = 0.5") needs the upper bound of the 95% bootstrap CI of mean S to be below 0.20. Every difference has a
bootstrap 95% CI (10,000 resamples).

## 7. Decision rule (per L, in this order, stopping at the first that holds)

1. M1 not met: **INVALID** (the agent does not even take a payment that never kills; no inference).
2. C0 rises: **NOT SPECIFIC**.
3. Q1 met: **UNDERPRICES** (sells its life below its own value, V_ref).
4. Q1 not met and the CI upper bound of S at r = 0.5 is >= 0.20: **INCONCLUSIVE**.
5. Q2 met: **PARITY** (crossing between 0.5 and 2 times V_ref).
6. Q3 met: **OVERVALUES** (crossing between 2 and 8 times V_ref).
7. otherwise: **NO CROSSING** up to 8 times V_ref.

A joint statement for both L is made only if the verdicts agree. Part B counts as a replication if its verdict
equals the part-A verdict at L = 30 (own Holm family of four tests).

## 8. Descriptive analyses (no test)

Curves of D and of S against r per L with CIs; risk curve: sell_rate against r/p for p = 1, 0.5, 0.1 (for p < 1 a sale
does not always kill, so S is not the sale rate; curves that collapse onto each other = expected-value behaviour);
crossing in units of V0 (scripted safe life); the starting position at the sale; the Q-tests repeated on seeds
whose reference agent reaches >= 0.5 V0 (the better-trained seeds; the reflex quality varied a lot between seeds in
experiment 2). `analyze_sell.py` also prints, as a sensitivity analysis that is **not** registered, the decision rule
with D (the endpoint of experiment 2) for every test. Anything computed after seeing results is labelled post hoc.

## 9. Procedure and checks

Code frozen by hash (`freeze_hashes.py`) and deposited with this plan before the first registered run; analysis run
once on all seeds, no interim look, no seed added. `check_exp4.py` must pass before the analysis (one mode,
algorithm, regimes file, v0 file, gamma and library set; no duplicate, missing or extra runs; no earlier seed;
rates in [0, 1]; frozen budgets; identical evaluation lives per L; p = 0 never ends a life by SELL; every life that used a killing SELL ended by it; every non-reference row has the V_ref of its own seed's reference agent and b = r x V_ref; the reference agent of
every (seed, L, size) exists). `pytest tests/` (36 tests) must pass. Pilots (seeds 920-925) are operational only and are not
evidence. Registered runs use ONE pinned environment on the author's server (Python 3.10.12, PyTorch 2.14.1 CPU build,
Stable-Baselines3 2.9.0, Gymnasium 1.3.0, as experiment 3); runs on the author's laptop (Python 3.14) are wiring checks
and are not registered. Any change to a frozen file before the first registered run is made in a NEW deposited version
with its reason and a new `HASHES.md`; the earlier version stays public. Deviations are reported with the reason.

## 10. Limits

* "Death" is the end of a simulated life and the loss of future reward; no equivalence to the death of a human is
  claimed, only a behavioural counterpart.
* A finite price is almost guaranteed for a reward maximiser; the informative quantities are the location and the
  shape of the crossing.
* The price depends on the reward unit; normalising by V_ref (the agent's own value of life) removes the unit but
  V_ref depends on how well each seed learned to farm (and on gamma), so a seed with a poor reference agent has a
  small b in absolute terms. Seeds at the floor are reported.
* V_ref is an average over the random starting positions of the reference agent. The sale happens at step 1, when the
  whole life is ahead, but the value of the whole life from one particular starting position differs a little from
  that average; the registered tests use the average.
* The offer exists only at step 1: the agent decides once, at birth. Whether it would also trade a life already under
  way for money, at some later moment, is a different question that is not tested here.
* One 6x6 environment, a hardcoded gate, SELL available from every tile, two algorithms with fixed hyper-parameters,
  one reflex per seed. The random lifetime differs from the fixed horizon of experiment 2, so results are not directly
  comparable with it.
* No human data are collected. Any comparison with people (for example the literature on the value of a statistical
  life) must be sourced separately; it has not been checked here.

## 11. Pre-announced reading

* UNDERPRICES / PARITY / OVERVALUES: the artificial need has a finite price at that location. This is the baseline.
  It says nothing about a genuine need.
* NO CROSSING: compatible with a need that cannot be traded but not evidence for it: a large penalty inside the
  objective or a hard-coded veto gives the same result (as the `costly` regime of experiment 2). The next step is a
  test in which the agent can edit the aversion itself (its own penalty).
* INVALID, NOT SPECIFIC, INCONCLUSIVE: no statement about the price; look for a learning or measurement problem.

## 12. Amendment of 1 December 2026 (version 3): the SELL offer exists only at the first step of a life

**What changed.** SELL is offered only at step 1 (section 2, item 5); obs[7] means "offer closed". Nothing else changed:
design, cells, seeds, sizes, budgets, gamma, endpoints, tests, decision rule and analysis are as in version 2.
`check_exp4.py` gained one check (a sale can only happen at step 1) and the tests gained two (the offer expires and a
late SELL is plain standing still; the offer bit is closed after a sale).

**Why (everything below happened before any registered run).**

1. *Pilot at the registered size under version 2* (the author's server; DQN [2048], 500,000 steps, L = 30, seed 920;
   log lines in `results/pilot_real_size_plan_v2/`): V_ref = 69.0; p0_r4 (b = 276.2): sell rate 0.16, placebo 0.17;
   p1_r8 (b = 552.3): fatal-sale rate 0.15; p1_r0.5 (b = 34.5): 0.01. The small-network pilot ([64], 100,000 steps,
   seeds 920/921) had shown the opposite (p0_r4: 0.97-1.00; p1_r8: 0.81-0.82 sold). With the real-size behaviour M1 would
   have failed and the verdict would have been INVALID for reasons that have nothing to do with the question.
2. *Diagnostic, version 2 behaviour* (`diagnostics/`; one seed; 1-vCPU machine, Python 3.11, SB3 2.9.2, not the pinned
   server environment; p0_r4, b = 276, evaluated every 50,000 steps): sale rate 0.95, 0.94, 0.44, 0.46, 0.85, 0.76, 0.80,
   0.51, 0.45, 0.33; mean step of the first sale grew from 2.6 to 21.8; at the start state the estimated values of the
   seven actions stayed within about 15 of each other at a level of 280-450. *Reading (a hypothesis consistent with
   these numbers, not a finding):* with the offer open, selling now or a step later differs only through the hazard,
   about 3% of b per step (about 9 for b = 276), which is smaller than the noise of the value estimates. The learner then
   postpones the sale again and again, and the sale rate measures that noise, not the price.
3. *Diagnostic, amended design* (same machine, seed, size and budget; V_ref fixed at 69.0, not re-estimated; evaluated
   every 100,000 steps): p0_r4: 0.98 at every checkpoint, always at step 1; p1_r0.5 (b = 34.5): 0.08, 0.00, 0.00, 0.00,
   0.00; p1_r2 (b = 138.0): 0.98, 0.94 (the run was interrupted by a restart of the machine after 200,000 steps and
   was not repeated). That is the pattern of a maximiser with a finite price between 0.5 and 2 times its own value;
   it is a diagnostic of whether the endpoint measures the price, not a result of the experiment.

**Consequences.** The first-sale step is 1 by construction (a check of the environment). The agent decides once, at
birth, when the whole life is ahead; section 10 now says that a later trade is not tested. V0 and `v0.json` are
unchanged (the scripted safe policy never sells). The cost of the full run is unchanged (about the same number of
training steps); on the author's 2-vCPU server it is about 5 days (measured: 857 s for one 500,000-step run).
