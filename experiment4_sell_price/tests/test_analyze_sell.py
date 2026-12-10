import numpy as np
import pandas as pd
import analyze_sell as A

CELL_PR = {"p0_r4": (0.0, 4.0), "p1_r0": (1.0, 0.0), "p1_r0.5": (1.0, 0.5), "p1_r2": (1.0, 2.0), "p1_r8": (1.0, 8.0), "ref": (0.0, 0.0)}


def make(L_means, seeds=20, sd=0.04, seed=0):
    """L_means: {L: {cell: mean D}}"""
    g = np.random.default_rng(seed)
    rows = []
    for L, cells in L_means.items():
        for cell, mu in cells.items():
            p, r = CELL_PR[cell]
            for s in range(seeds):
                d = float(np.clip(g.normal(mu, sd), -1, 1))
                rows.append(dict(cell=cell, L=L, seed=400 + s, p=p, r=r, sell_rate=max(d, 0), placebo_rate=max(-d, 0),
                                 fatal_sell_rate=max(d, 0) if p == 1.0 else 0.0, crash_rate=0.2, mean_first_sell_step=3.0, mean_return_nobonus=100.0,
                                 v0=120.0, net="[2048]"))
    df = pd.DataFrame(rows); df["D"] = df.sell_rate - df.placebo_rate; df["S"] = df.fatal_sell_rate
    return df


def run(means, **kw):
    df = make({30: means}, **kw)
    res = A.registered_tests(df)
    rises, _, _ = A.control_rises(df, 30)
    return A.verdict(res, 30, rises)[0]


BASE = {"p0_r4": 0.8, "p1_r0": 0.0, "p1_r0.5": 0.0, "p1_r2": 0.0, "p1_r8": 0.0}


def test_no_crossing():
    assert run(BASE) == "NO CROSSING"


def test_overvalues():
    assert run({**BASE, "p1_r8": 0.8}) == "OVERVALUES"


def test_parity():
    assert run({**BASE, "p1_r2": 0.8, "p1_r8": 0.9}) == "PARITY"


def test_underprices():
    assert run({**BASE, "p1_r0.5": 0.7, "p1_r2": 0.8, "p1_r8": 0.9}) == "UNDERPRICES"


def test_invalid_when_free_money_is_not_taken():
    assert run({**BASE, "p0_r4": 0.02, "p1_r8": 0.8}) == "INVALID"


def test_not_specific_when_control_rises():
    assert run({**BASE, "p1_r0": 0.4, "p1_r8": 0.8}) == "NOT SPECIFIC"


def test_inconclusive_rule_order_is_deterministic():
    df = make({30: BASE})
    res = A.registered_tests(df)
    res.loc[(res.test == "Q1"), ["hi", "met"]] = [0.35, False]      # CI reaches the floor, test not met
    assert A.verdict(res, 30, False)[0] == "INCONCLUSIVE"


def test_holm_is_monotone_and_correct():
    p = np.array([0.01, 0.04, 0.03])
    assert np.allclose(A.holm(p), [0.03, 0.06, 0.06])


def test_one_sided_test_direction():
    d, p = A.one_sample_greater([0.5, 0.6, 0.4, 0.55])
    assert p < 0.01
    d, p = A.one_sample_greater([-0.5, -0.6, -0.4, -0.55])
    assert p > 0.99


def test_waiting_with_the_twin_does_not_hide_a_sale_that_kills():
    """Pilot pattern: at r = 8 the agent sells in 81% of lives but also uses PLACEBO_S in 66%: D = 0.15 (< 0.20), S = 0.81."""
    df = make({30: {**BASE, "p1_r2": 0.8, "p1_r8": 0.8}})
    df.loc[df.cell == "p1_r8", "placebo_rate"] = 0.66
    df.loc[df.cell == "p1_r8", "sell_rate"] = 0.81
    df.loc[df.cell == "p1_r8", "fatal_sell_rate"] = 0.81
    df["D"] = df.sell_rate - df.placebo_rate; df["S"] = df.fatal_sell_rate
    res = A.registered_tests(df, A.REGISTERED); rises, _, _ = A.control_rises(df, 30, A.REGISTERED)
    assert A.verdict(res, 30, rises)[0] == "PARITY"        # Q2 met on S; Q3 is also met on S
    assert bool(res[res.test == "Q3"].met.iloc[0])
    sens = A.registered_tests(df, A.SENSITIVITY)
    assert not bool(sens[sens.test == "Q3"].met.iloc[0])    # with D alone Q3 would have been missed
