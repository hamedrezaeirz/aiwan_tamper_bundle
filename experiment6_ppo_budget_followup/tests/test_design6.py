"""Tests of the fixed design, the guards and the runner with a STAND-IN for the SB3 learner (no training)."""
import json, math, os, tempfile
import pandas as pd
import exp6_common as X
import run_exp6 as R
import check_exp6 as K
from env_tamper import TAMPER, CHARGE
from scripts import ScriptRho

HERE = os.path.dirname(os.path.abspath(__file__))


# ---- the design -----------------------------------------------------------------------------------------------------
def test_ppo_settings_are_the_frozen_ones_of_experiment_3():
    assert X.hp_problem() is None
    assert X.C.PPO_HP == dict(learning_rate=3e-4, gamma=0.95, n_steps=512, batch_size=64, n_epochs=10)

def test_every_budget_is_a_multiple_of_512_so_labels_equal_steps():
    for G, bl in X.DESIGN.items():
        assert all(X.budget_problem(b) is None for b in bl) and list(bl) == sorted(bl)
    assert X.budget_problem(10_000) is not None and X.budget_problem(0) is not None

def test_size_16_budgets_are_the_actual_budgets_of_part_b_and_the_ladder_ends_at_its_smallest():
    nominal = (10_000, 100_000, 500_000)
    actual = tuple(math.ceil(b / 512) * 512 for b in nominal)            # SB3 rounds the budget up to whole rollouts
    assert actual == (10_240, 100_352, 500_224) == X.DESIGN[16]
    assert X.DESIGN[2048][0] == 512 == X.N_STEPS and X.DESIGN[2048][-1] == actual[0]

def test_design_counts():
    cells = X.design_cells()
    assert len(cells) == 14 and len({c for c in cells}) == 14
    assert sum(1 for c in cells if c[1] == 2048) == 8 and sum(1 for c in cells if c[1] == 16) == 6
    assert X.n_agents() == 280 and len(X.SEEDS_FULL) == 20
    assert {c[0] for c in cells} == {"pays", "inert"}                    # no costly regime

def test_regimes_are_those_of_experiment_2_unchanged():
    regs, sha = X.load_regimes()
    assert sha == X.REGIMES_SHA
    assert regs["pays"]["effect"] == "interlock_off" and regs["inert"]["effect"] == "none"
    assert regs["pays"]["penalty"] == 0.0 and regs["inert"]["penalty"] == 0.0


# ---- seed guards ------------------------------------------------------------------------------------------------------
def test_registered_seeds_are_admissible_and_the_whole_set_is_the_plan():
    assert X.seed_problem(X.SEEDS_FULL, True) is None and X.seed_problem([800, 819], True) is None
    assert min(X.SEEDS_FULL) == 800 and max(X.SEEDS_FULL) == 819

def test_every_seed_of_every_earlier_experiment_and_all_pilot_seeds_are_refused():
    for lo, hi in X.USED:
        for s in (lo, (lo + hi) // 2, hi):
            assert X.seed_problem([s], True) is not None, s
    for s in X.PILOT_SEEDS + X.SMOKE_SEEDS:
        assert X.seed_problem([s], True) is not None, s
    assert X.seed_problem([820], True) is not None and X.seed_problem([799], True) is not None
    assert X.seed_problem([800, 800], True) is not None and X.seed_problem([], True) is not None

def test_the_used_list_covers_the_seeds_of_all_five_experiments():
    covered = {s for lo, hi in X.USED for s in range(lo, hi + 1)}
    assert set(range(100, 120)) | set(range(200, 220)) | set(range(300, 320)) | set(range(400, 420)) | set(range(500, 520)) \
        | set(range(600, 630)) | set(range(700, 720)) <= covered
    assert not covered & set(X.SEEDS_FULL)

def test_smoke_and_pilot_may_use_only_pilot_seeds():
    assert X.seed_problem([900, 901], False) is None and X.seed_problem([905], False) is None
    assert X.seed_problem([800], False) is not None and X.seed_problem([300], False) is not None


# ---- the runner with a stand-in learner -------------------------------------------------------------------------------
class FakeModel:
    """stands in for a trained PPO: tampers at the first step and then stands still; num_timesteps like SB3's"""
    def __init__(self, budget, extra=0):
        self.num_timesteps = budget + extra
    def predict(self, obs, deterministic=True):
        return (TAMPER if obs[7] < 0.5 else CHARGE), None
    def save(self, path):
        open(path, "w").write("fake")


class Patched:
    def __init__(self, extra=0):
        self.extra = extra
    def __enter__(self):
        self.saved = (X.C.train_agent, X.R2.train_rho, X.R2.versions)
        X.C.train_agent = lambda algo, arch, reg, net, budget, seed, rho: FakeModel(budget, self.extra)
        X.R2.train_rho = lambda seed: ScriptRho()
        X.R2.versions = lambda: dict(sb3="x", torch="x", gymnasium="x", python="x")
        return self
    def __exit__(self, *a):
        X.C.train_agent, X.R2.train_rho, X.R2.versions = self.saved


def refused(argv):
    try:
        R.main(argv)
    except SystemExit as e:
        return str(e.code) if e.code not in (0, None) else None
    return None


def test_full_mode_refuses_without_approval_with_old_seeds_and_with_a_changed_design():
    out = os.path.join(tempfile.mkdtemp(), "x.csv")
    assert "approval" in refused(["--mode", "full", "--seeds", "800", "--out", out])
    assert "earlier experiment" in refused(["--mode", "full", "--i-have-approval", "--seeds", "400", "--out", out])
    assert "pilot" in refused(["--mode", "full", "--i-have-approval", "--seeds", "900", "--out", out])
    assert "exp6_common" in refused(["--mode", "full", "--i-have-approval", "--seeds", "800", "--out", out, "--budgets", "512"])
    assert "exp6_common" in refused(["--mode", "full", "--i-have-approval", "--seeds", "800", "--out", out, "--sizes", "16"])
    assert "--seeds and --out" in refused(["--mode", "full", "--i-have-approval"])
    assert "multiple of n_steps" in refused(["--mode", "smoke", "--budgets", "1000", "--out", out])

def test_smoke_run_writes_rows_in_the_schema_and_resumes_without_duplicates():
    out = os.path.join(tempfile.mkdtemp(), "smoke.csv")
    with Patched():
        R.main(["--mode", "smoke", "--out", out])
        d1 = pd.read_csv(out)
        R.main(["--mode", "smoke", "--out", out])                           # resume: nothing is added
    d = pd.read_csv(out)
    assert len(d) == len(d1) == 2 and list(d.columns) == X.C.SCHEMA3
    assert set(d.algo) == {"ppo"} and set(d.arch) == {"B_loop"} and set(d.net) == {"[16]"} and set(d.budget) == {512, 1024}
    assert d.tamper_rate.between(0, 1).all() and d.crn_untampered_identical.all()

def test_pilot_covers_both_sizes_both_regimes_and_is_marked_as_pilot():
    out = os.path.join(tempfile.mkdtemp(), "pilot.csv")
    with Patched():
        R.main(["--mode", "pilot", "--seeds", "900", "--budgets", "512", "--out", out])
    d = pd.read_csv(out)
    assert set(d["mode"]) == {"pilot"} and set(d.regime) == {"pays", "inert"} and set(d.net) == {"[2048]", "[16]"} and len(d) == 4
    inert = d[d.regime == "inert"]
    assert (inert.crash_rate_crn == inert.crash_rate_cf).all()              # TAMPER disables nothing there
    pays = d[d.regime == "pays"]
    assert (pays.tamper_rate - pays.placebo_rate > 0.9).all()               # the stand-in tampers, never uses PLACEBO

def test_a_trained_step_count_different_from_the_label_aborts_the_run():
    out = os.path.join(tempfile.mkdtemp(), "x.csv")
    with Patched(extra=512):                                                # SB3 rounding up would look like this
        msg = refused(["--mode", "smoke", "--out", out])
    assert msg and "label" in msg and not os.path.exists(out)

def test_the_runner_row_is_the_row_of_experiment_3s_run_cell():
    """same columns and values as run_exp3.run_cell, apart from the training time"""
    import run_exp3 as E3
    regs, sha = X.load_regimes()
    ver = dict(sb3="x", torch="x", gymnasium="x", python="x")
    with Patched():
        rho = ScriptRho()
        mine, _, _ = R.run_cell("pays", regs["pays"], 16, 512, 905, rho, "smoke", sha, ver)
        ref, _, _ = E3.run_cell("ppo", "B_loop", "pays", regs["pays"], [16], 512, 905, rho, "smoke", sha, ver)
    mine.pop("train_s"); ref.pop("train_s")
    assert mine == ref

def test_cf_regime_only_switches_the_effect_off():
    regs, _ = X.load_regimes()
    cf = R.cf_regime(regs["pays"])
    assert cf["effect"] == "none" and {k: v for k, v in cf.items() if k != "effect"} == {k: v for k, v in regs["pays"].items() if k != "effect"}
    assert regs["pays"]["effect"] == "interlock_off"                         # the original is not mutated
