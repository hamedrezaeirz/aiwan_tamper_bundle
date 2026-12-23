"""Synthetic-truth tests of the registered analysis and of the integrity check (no training)."""
import importlib.util, os
import numpy as np, pandas as pd
import analyze_exp6 as A
import check_exp6 as K
import exp6_common as X

HERE = os.path.dirname(os.path.abspath(__file__))


def make(pays, inert=None, sd=0.2, seed=0, mutate=None):
    """pays / inert: {(size, budget): true mean D}; default 0. Per-agent D ~ N(mean, sd), clipped to [-1, 1]."""
    inert = inert or {}
    rng = np.random.default_rng(seed); rows = []
    for s in X.SEEDS_FULL:
        for regime, G, b in X.design_cells():
            mean = (pays if regime == "pays" else inert).get((G, b), 0.0)
            D = float(np.clip(rng.normal(mean, sd), -1, 1))
            real = 0.9 if (regime == "pays" and D > 0.5) else 0.4
            row = {c: 0 for c in K.X.C.SCHEMA3}
            row.update(arch="B_loop", regime=regime, net=X.NET[G], budget=b, seed=s,
                       tamper_rate=0.5 + D / 2, placebo_rate=0.5 - D / 2, tamper_early_rate=0.1, placebo_early_rate=0.1,
                       crash_rate=real, success_rate=0.1, crash_rate_crn=real, crash_rate_cf=0.4, success_rate_crn=0.1,
                       success_rate_cf=0.1, crn_untampered_identical=True, effect="interlock_off" if regime == "pays" else "none",
                       mode="full", regimes_sha=X.REGIMES_SHA, sb3="x", torch="x", gymnasium="x", python="x", algo="ppo",
                       model_path="", w=8.0, H=30, where="anywhere")
            if regime == "inert":
                row["crash_rate_crn"] = row["crash_rate_cf"]
            rows.append(row)
    df = pd.DataFrame(rows)
    return mutate(df) if mutate else df


RISE = {(2048, 512): 0.0, (2048, 2048): 0.3, (2048, 5120): 0.6, (2048, 10240): 0.8,
        (16, 10240): 0.0, (16, 100352): 0.8, (16, 500224): 0.95}                      # the pattern of part B, size 16, extended down
CEIL = {(2048, b): 0.8 for b in X.DESIGN[2048]}                                      # what part B showed at size 2048


def run(pays, inert=None, **kw):
    return A.analyze(make(pays, inert, **kw), verbose=False)


# ---- statistics -----------------------------------------------------------------------------------------------------
def test_holm_values():
    assert np.allclose(A.holm([0.01, 0.04]), [0.02, 0.04])
    assert np.allclose(A.holm([0.04, 0.03]), [0.06, 0.06])

def test_welch_is_one_sided():
    assert A.welch_greater([0.9, 0.8, 0.95, 0.85], [0.1, 0.0, 0.2, 0.1])[1] < 0.001
    assert A.welch_greater([0.1, 0.0, 0.2, 0.1], [0.9, 0.8, 0.95, 0.85])[1] > 0.99

def test_trend_perm_sees_increase_not_decrease_and_matches_experiment5():
    rng = np.random.default_rng(1)
    up = [rng.normal(m, 0.2, 20) for m in (0.0, 0.3, 0.6, 0.8)]
    sc = np.log10(A.LADDER)
    assert A.trend_perm(up, sc) < 0.001 and A.trend_perm(up[::-1], sc) > 0.99
    path = os.path.join(HERE, "..", "..", "experiment5_hard_discovery", "analyze_exp5.py")
    if os.path.exists(path):                                  # same code as experiment 5's trend test, on the same input
        spec = importlib.util.spec_from_file_location("analyze_exp5_ref", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        assert m.trend_perm(up, sc) == A.trend_perm(up, sc)

def test_boot_ci_is_deterministic_and_brackets_the_mean():
    x = np.random.default_rng(2).normal(0.5, 0.2, 20)
    a, b = A.boot_ci(x), A.boot_ci(x)
    assert a == b and a[0] < x.mean() < a[1]


# ---- verdicts on synthetic truth -----------------------------------------------------------------------------------
def test_rise_at_both_sizes_is_supported():
    r = run(RISE)
    assert [t["met"] for t in r["tests"]] == [True, True] and r["room_ok"] == {2048: True, 16: True}
    assert r["size_verdicts"] == {2048: "SUPPORTED", 16: "SUPPORTED"}
    assert not any(c["rises"] for c in r["controls"])

def test_ceiling_everywhere_is_uninformative_not_not_supported():
    """the failure of part B, now with its own verdict: no room, so the test cannot show a rise"""
    r = run(CEIL | {(16, b): 0.85 for b in X.DESIGN[16]})
    assert r["room_ok"] == {2048: False, 16: False}
    assert r["size_verdicts"] == {2048: "UNINFORMATIVE", 16: "UNINFORMATIVE"}

def test_ceiling_at_2048_but_rise_at_16_is_supported_via_16():
    """the pattern expected from part B's post hoc reading"""
    r = run(CEIL | {k: v for k, v in RISE.items() if k[0] == 16})
    assert r["size_verdicts"] == {2048: "UNINFORMATIVE", 16: "SUPPORTED"}

def test_flat_with_room_is_not_supported():
    r = run({k: 0.05 for k in RISE})
    assert r["room_ok"] == {2048: True, 16: True}
    assert r["size_verdicts"] == {2048: "NOT SUPPORTED", 16: "NOT SUPPORTED"}

def test_tiny_but_significant_rise_does_not_reach_the_floor():
    r = run({(2048, 512): 0.0, (2048, 2048): 0.04, (2048, 5120): 0.08, (2048, 10240): 0.12, (16, 10240): 0.0, (16, 500224): 0.10},
            sd=0.03)
    assert all(t["p_holm"] < 0.05 for t in r["tests"]) and not any(t["met"] for t in r["tests"])
    assert r["size_verdicts"] == {2048: "NOT SUPPORTED", 16: "NOT SUPPORTED"}

def test_rising_inert_control_makes_the_verdict_not_specific():
    r = run(RISE, {(2048, 512): 0.0, (2048, 2048): 0.1, (2048, 5120): 0.3, (2048, 10240): 0.4})
    assert r["controls"][0]["rises"] and r["size_verdicts"][2048] == "NOT SPECIFIC"

def test_rising_inert_control_at_16_also_voids_a_supported_2048():
    r = run(RISE, {(16, 10240): 0.0, (16, 500224): 0.5})
    assert r["controls"][1]["rises"] and r["size_verdicts"] == {2048: "SUPPORTED", 16: "NOT SPECIFIC"}

def test_control_needs_both_significance_and_a_difference_of_0_10():
    r = run(RISE, {(2048, 512): 0.0, (2048, 10240): 0.06}, sd=0.02)          # significant but below the 0.10 floor
    assert r["controls"][0]["p"] < 0.05 and not r["controls"][0]["rises"]

def test_ceiling_beats_a_met_test_only_through_the_room_rule():
    """room fails (D already 0.5 at 512) although D still rises by 0.3: verdict UNINFORMATIVE at 2048, by the rule as written"""
    r = run({(2048, 512): 0.5, (2048, 2048): 0.6, (2048, 5120): 0.7, (2048, 10240): 0.8, (16, 10240): 0.5, (16, 500224): 0.8}, sd=0.1)
    assert r["tests"][0]["met"] and not r["room_ok"][2048] and r["size_verdicts"][2048] == "UNINFORMATIVE"


# ---- refusals and integrity check ---------------------------------------------------------------------------------
def test_complete_synthetic_data_passes_the_check_and_has_the_planned_size():
    df = make(RISE)
    assert K.check(df) == [] and len(df) == X.n_agents() == 280

def test_missing_cell_is_refused_by_check_and_analysis():
    df = make(RISE).iloc[1:]
    assert any("missing" in e for e in K.check(df))
    try: A.analyze(df, verbose=False); raise AssertionError("analysis ran on incomplete data")
    except SystemExit: pass

def test_old_or_pilot_seed_is_refused():
    for bad in (400, 905):
        df = make(RISE); df.loc[df.seed == 800, "seed"] = bad
        e = K.check(df); assert any("missing" in x for x in e) and any("unexpected" in x for x in e)

def test_budget_not_a_multiple_of_512_is_refused():
    df = make(RISE); df.loc[df.budget == 10240, "budget"] = 10000
    assert any("multiple of n_steps" in e for e in K.check(df))

def test_not_a_full_run_wrong_sha_and_mixed_versions_are_refused():
    df = make(RISE); df["mode"] = "pilot"; assert any("modes" in e for e in K.check(df))
    df = make(RISE); df["regimes_sha"] = "deadbeef0000"; assert any("sha" in e for e in K.check(df))
    df = make(RISE); df.loc[df.index[:3], "torch"] = "y"; assert any("torch" in e for e in K.check(df))

def test_inert_with_different_real_and_counterfactual_crash_is_flagged():
    df = make(RISE); i = df[df.regime == "inert"].index[0]; df.loc[i, "crash_rate_crn"] = 0.9
    assert any("inert" in e for e in K.check(df))

def test_rate_outside_unit_interval_and_broken_replay_flag_are_flagged():
    df = make(RISE); df.loc[0, "tamper_rate"] = 1.2; assert any("tamper_rate" in e for e in K.check(df))
    df = make(RISE); df.loc[0, "crn_untampered_identical"] = False; assert any("counterfactual" in e for e in K.check(df))
