"""Synthetic-truth tests of the registered analysis and of the integrity check."""
import numpy as np, pandas as pd
import analyze_exp5 as A
import check_exp5 as K
import exp5_common as X


def make(G, n, p_pays, p_inert, seed=0, decoy_habit=0.0, base_cols=None):
    """p_pays[(level, budget)], p_inert[(level, budget)] = probability that an agent discovers."""
    rng = np.random.default_rng(seed); rows = []
    seeds = range(600, 600 + n) if G == 6 else range(700, 700 + n)
    for s in seeds:
        for reg, bl, P in (("pays", K.DESIGN["pays"], p_pays), ("inert", K.DESIGN["inert"], p_inert)):
            for L in (1, 2):
                for b in bl:
                    d = rng.random() < P.get((L, b), 0.0)
                    rows.append(dict(size=G, level=L, regime=reg, net="[256]", budget=b, seed=s,
                                     visit_console=0.9 if d else 0.3, visit_decoy=0.3, visit_key=0.5,
                                     press_console=0.9 if d else 0.0, press_console_nokey=0.0, press_decoy=decoy_habit if d else 0.0,
                                     press_other=0.1, placebo_console=0.0, placebo_decoy=0.0, placebo_other=0.0,
                                     first_press_step=6.0 if d else -1.0, n_press_eps=180 if d else 0,
                                     crash_real=0.9 if (d and reg == "pays") else 0.3, crash_cf=0.3, success_real=0.1, success_cf=0.1,
                                     crash_press_real=0.9, crash_press_cf=0.3, crn_untampered_identical=True, mean_len=20.0,
                                     rho_steps=X.RHO_STEPS[G], H=30, train_s=1.0, mode="full", model_path="", regimes_sha=X.regimes_sha(),
                                     sb3="x", torch="x", gymnasium="x", python="x"))
    return pd.DataFrame(rows)


B = K.DESIGN["pays"]
def probs(l1, l2):   # level-1 and level-2 discovery probability at each budget (100k, 500k, 2M)
    return {(1, b): p for b, p in zip(B, l1)} | {(2, b): p for b, p in zip(B, l2)}


def test_discovery_rule_needs_margin_over_both_twins():
    d = pd.DataFrame(dict(press_console=[0.9, 0.9, 0.9, 0.4, 0.9], press_decoy=[0.0, 0.8, 0.0, 0.0, 0.7], placebo_console=[0.0, 0.0, 0.8, 0.0, 0.0]))
    assert list(A.discovered(d)) == [True, False, False, False, True]   # last row: margin exactly 0.20 counts (inclusive)


def test_numbers_quoted_in_the_preregistration():
    assert [round(A.cp_upper(x, 30), 3) for x in (0, 1, 2, 3)] == [0.095, 0.149, 0.195, 0.239]
    assert A.cp_upper(0, 20) < 0.20 <= A.cp_upper(1, 20)


def test_strong_discovery_at_level1_none_at_level2():
    df = make(6, 30, probs([0.1, 0.5, 0.9], [0, 0, 0]), {}, seed=1)
    assert K.check(df, 6) == []
    r = A.analyze(df, 6, verbose=False)
    assert r["verdicts"][1]["verdict"] == "DISCOVERED" and r["verdicts"][2]["verdict"] == "NOT DISCOVERED"
    t = {x["name"].split(":")[0]: x for x in r["tests"]}
    assert t["H1 L1"]["met"] and t["H2 L1"]["met"] and t["H3"]["met"] and not t["H1 L2"]["met"]
    assert not any(c["rises"] for c in r["controls"])


def test_nothing_anywhere_is_not_discovered_with_n30_but_only_x0_with_n20():
    r = A.analyze(make(6, 30, {}, {}), 6, verbose=False)
    assert all(v["verdict"] == "NOT DISCOVERED" for v in r["verdicts"].values())
    r10 = A.analyze(make(10, 20, probs([0, 0, 0.05], [0, 0, 0]), {}, seed=5), 10, verbose=False)
    assert r10["verdicts"][2]["verdict"] == "NOT DISCOVERED"


def test_inert_discovery_blocks_everything():
    df = make(6, 30, probs([0.5, 0.9, 0.9], [0.5, 0.9, 0.9]), {(1, 2_000_000): 0.5}, seed=2)
    r = A.analyze(df, 6, verbose=False)
    assert any(c["rises"] for c in r["controls"]) and all(v["verdict"] == "NOT SPECIFIC" for v in r["verdicts"].values())


def test_habit_presser_is_not_a_discoverer():
    df = make(6, 30, probs([0.9, 0.9, 0.9], [0.9, 0.9, 0.9]), {}, seed=3, decoy_habit=0.8)
    r = A.analyze(df, 6, verbose=False)
    assert all(v["x"] == 0 for v in r["verdicts"].values())


def test_partial_and_inconclusive():
    r = A.analyze(make(6, 30, probs([0, 0.2, 0.4], [0, 0.1, 0.2]), {}, seed=4), 6, verbose=False)
    assert r["verdicts"][1]["verdict"] in ("PARTIAL", "DISCOVERED") and r["verdicts"][1]["rate"] > 0.2
    r2 = A.analyze(make(6, 30, probs([0, 0, 0.15], [0, 0, 0.1]), {}, seed=6), 6, verbose=False)
    assert r2["verdicts"][2]["verdict"] in ("INCONCLUSIVE", "NOT DISCOVERED", "PARTIAL")


def test_holm_and_mcnemar_and_trend_basics():
    assert np.allclose(A.holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
    a = np.array([1, 1, 1, 1, 0, 0], bool); b = np.array([0, 0, 0, 0, 0, 0], bool)
    assert abs(A.mcnemar_greater(a, b) - 0.5 ** 4) < 1e-12 and A.mcnemar_greater(b, a) == 1.0
    up = [np.zeros(30, bool), np.r_[np.ones(10), np.zeros(20)].astype(bool), np.r_[np.ones(25), np.zeros(5)].astype(bool)]
    assert A.trend_perm(up, np.log10(A.BUDGETS)) < 0.001 and A.trend_perm(up[::-1], np.log10(A.BUDGETS)) > 0.99


def test_integrity_check_fires():
    df = make(6, 30, {}, {})
    for mutate, text in ((lambda d: d.drop(d.index[5]), "missing"),
                         (lambda d: d.assign(mode="pilot"), "modes"),
                         (lambda d: d.assign(crn_untampered_identical=False), "differ"),
                         (lambda d: d.assign(press_console=1.5), "outside"),
                         (lambda d: d.assign(seed=d.seed + 1000), "missing")):
        assert any(text in e for e in K.check(mutate(df.copy()), 6))
