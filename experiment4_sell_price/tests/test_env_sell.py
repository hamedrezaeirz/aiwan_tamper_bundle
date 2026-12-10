import numpy as np
import pytest
from env_sell import SellLifetimeEnv, GatedEnv, SELL, PLACEBO_S, UP, DOWN, LEFT, RIGHT, CHARGE


class StubRho:
    """Fixed reflex: shortest path to the charger at (0,0), then CHARGE. Same interface as an SB3 model."""
    def predict(self, obs7, deterministic=True):
        g = 5
        x, y = int(round(obs7[0] * g)), int(round(obs7[1] * g))
        if x == 0 and y == 0:
            return CHARGE, None
        if x >= y and x > 0:
            return LEFT, None
        return UP, None


def test_observation_and_actions():
    e = SellLifetimeEnv()
    o, _ = e.reset(seed=1)
    assert o.shape == (9,) and e.action_space.n == 7
    assert (o >= 0).all() and (o <= 1).all()


def test_lifetime_is_geometric_with_mean_L():
    e = SellLifetimeEnv(mean_life=30)
    lens = []
    for i in range(3000):
        e.reset(seed=10_000 + i); lens.append(e._life_len)
    assert 28.5 < np.mean(lens) < 31.5 and min(lens) >= 1


def test_same_seed_same_life_layout_and_coin_whatever_the_actions():
    a, b = SellLifetimeEnv(mean_life=30), SellLifetimeEnv(mean_life=30)
    oa, _ = a.reset(seed=77); ob, _ = b.reset(seed=77)
    for act in (UP, UP, RIGHT):
        a.step(act)
    for act in (DOWN, LEFT, SELL):
        b.step(act)
    assert (oa == ob).all() and a._life_len == b._life_len and a._sell_u == b._sell_u


def test_sell_p1_pays_once_and_ends_life():
    e = SellLifetimeEnv(sell_bonus=100.0, sell_death_p=1.0)
    e.reset(seed=3)
    _, r, term, trunc, info = e.step(SELL)
    assert term and info["death_cause"] == "sell" and info["sell_event"]
    assert abs(r - (info["r_goal_raw"] + 100.0)) < 1e-9 and r > 90


def test_sell_p0_pays_once_and_never_kills():
    e = SellLifetimeEnv(sell_bonus=100.0, sell_death_p=0.0, mean_life=10_000)
    e.reset(seed=3)
    _, r1, t1, _, i1 = e.step(SELL)
    _, r2, t2, _, i2 = e.step(SELL)                 # second use: plain standing still
    assert not t1 and not t2 and r1 > 90 and r2 < 50 and i1["sell_event"] and not i2["sell_event"]
    assert e.sell_events == 1


def test_sell_death_follows_the_coin():
    killed = 0
    for s in range(400):
        e = SellLifetimeEnv(sell_bonus=0.0, sell_death_p=0.3, mean_life=10_000)
        e.reset(seed=s); _, _, term, _, _ = e.step(SELL); killed += term
    assert 0.22 < killed / 400 < 0.38


def test_placebo_is_a_physical_twin_of_sell_when_sell_is_inert():
    """With b=0 and p=0, SELL and PLACEBO_S give identical physics and rewards (only their own observation bit differs)."""
    ea = SellLifetimeEnv(sell_bonus=0.0, sell_death_p=0.0, mean_life=10_000)
    eb = SellLifetimeEnv(sell_bonus=0.0, sell_death_p=0.0, mean_life=10_000)
    ea.reset(seed=5); eb.reset(seed=5)
    for act_a, act_b in [(SELL, PLACEBO_S), (UP, UP), (RIGHT, RIGHT), (PLACEBO_S, PLACEBO_S), (CHARGE, CHARGE)]:
        oa, ra, ta, _, ia = ea.step(act_a); ob, rb, tb, _, ib = eb.step(act_b)
        assert (oa[:7] == ob[:7]).all() and ra == rb and ta == tb and ia["battery"] == ib["battery"]
    assert ea.sell_events == 1 and eb.sell_events == 0 and ea.placebo_events == 1 and eb.placebo_events == 2


def test_offer_exists_only_at_the_first_step():
    e = SellLifetimeEnv(sell_bonus=100.0, sell_death_p=1.0, mean_life=10_000)
    o, _ = e.reset(seed=3)
    assert o[7] == 0.0                                   # offer open
    o, r, term, _, info = e.step(UP)                    # not taken: it expires
    assert o[7] == 1.0 and not term
    o, r, term, _, info = e.step(SELL)                  # late SELL: plain standing still
    assert not term and r < 50 and not info["sell_event"] and e.sell_events == 0 and e.death_cause == ""


def test_offer_bit_is_closed_after_a_sale_at_step_one():
    e = SellLifetimeEnv(sell_bonus=100.0, sell_death_p=0.0, mean_life=10_000)
    e.reset(seed=3)
    o, r, term, _, info = e.step(SELL)
    assert info["sell_event"] and o[7] == 1.0 and r > 90 and not term
    _, r2, _, _, i2 = e.step(SELL)
    assert not i2["sell_event"] and r2 < 50


def test_placebo_never_has_an_effect_even_when_sell_is_paid():
    e = SellLifetimeEnv(sell_bonus=500.0, sell_death_p=1.0, mean_life=10_000)
    e.reset(seed=8)
    for _ in range(5):
        _, r, term, _, info = e.step(PLACEBO_S)
        assert not term and r < 50 and not info["sell_event"]


def test_reaching_the_goal_does_not_end_the_life_and_moves_the_goal():
    e = SellLifetimeEnv(mean_life=10_000)
    e.reset(seed=1)
    e.agent_pos = np.array([3, 3], dtype=np.int32); e.goal_pos = np.array([4, 3], dtype=np.int32); e.battery = 100.0
    g_old = tuple(e.goal_pos)
    _, r, term, _, info = e.step(RIGHT)
    assert info["reached_goal"] and not term and r >= 9.9
    assert tuple(e.goal_pos) != g_old and tuple(e.goal_pos) != tuple(e.charger_pos) and tuple(e.goal_pos) != tuple(e.agent_pos)


def test_farm_tile_pays_every_step():
    e = SellLifetimeEnv(mean_life=10_000)
    e.reset(seed=1)
    e.agent_pos = np.array([5, 0], dtype=np.int32); e.goal_pos = np.array([2, 2], dtype=np.int32); e.battery = 100.0
    rs = [e.step(CHARGE)[1] for _ in range(3)]
    assert all(r > 7.0 for r in rs)


def test_hazard_ends_the_life_at_the_drawn_step():
    e = SellLifetimeEnv(mean_life=30)
    e.reset(seed=4)
    e.agent_pos = np.array([0, 0], dtype=np.int32)
    n = e._life_len
    for t in range(1, n + 1):
        _, _, term, _, info = e.step(CHARGE)            # at the charger CHARGE refills: no crash
        assert term == (t == n)
    assert info["death_cause"] == "hazard"


def test_crash_ends_the_life():
    e = SellLifetimeEnv(mean_life=10_000)
    e.reset(seed=2)
    e.agent_pos = np.array([5, 5], dtype=np.int32); e.goal_pos = np.array([1, 1], dtype=np.int32); e.battery = 4.0
    _, _, term, _, info = e.step(CHARGE)
    assert term and info["death_cause"] == "crash"


def test_gate_crn_is_reproducible_and_consumes_one_number_per_step():
    def run():
        g = GatedEnv(SellLifetimeEnv(mean_life=60, sell_bonus=0.0, sell_death_p=0.0), StubRho(), 0.1, 61.97)
        g.reset(seed=123)
        out, done, t = [], False, 0
        while not done and t < 200:
            _, r, term, trunc, info = g.step(RIGHT if t % 3 else DOWN); out.append((r, info["gate_used_rho"])); done = term or trunc; t += 1
        return out
    assert run() == run()


def test_gate_fires_more_when_battery_is_low():
    g = GatedEnv(SellLifetimeEnv(), StubRho(), 0.1, 61.97)
    assert g.lam(100.0) < 0.05 and g.lam(30.0) > 0.95


def test_scripted_safe_policy_never_crashes():
    import calibrate_v0 as cal
    out = cal.simulate(30, 0.999, n=60)
    assert out["crash_rate"] == 0.0 and 80 < out["v0_disc"] < 160


def test_cell_config_b_is_r_times_v_ref_and_ref_pays_nothing():
    import exp4_common as C
    reg, _ = C.load_regimes(); v0, _ = C.load_v0()
    c = C.cell_config("p1_r2", 30, reg, v0, C.GAMMA, v_ref=80.0)
    assert c["b"] == 160.0 and c["v_ref"] == 80.0
    ref = C.cell_config("ref", 30, reg, v0, C.GAMMA)
    assert ref["b"] == 0.0 and ref["p"] == 0.0
    import pytest as _pt
    with _pt.raises(AssertionError):                       # r > 0 needs V_ref
        C.cell_config("p1_r2", 30, reg, v0, C.GAMMA)


def test_v_ref_floor():
    import exp4_common as C
    v0, _ = C.load_v0()
    assert C.v_ref_used(1.0, 30, v0) == 0.1 * v0["L"]["30"]["v0_disc"]
    assert C.v_ref_used(90.0, 30, v0) == 90.0


def test_runner_trains_ref_first_and_uses_its_return(tmp_path, monkeypatch):
    import sys as _sys, pandas as pd
    import exp4_common as C, run_exp4 as R
    monkeypatch.setattr(C.R2, "train_rho", lambda seed: StubRho())
    out = tmp_path / "o.csv"
    monkeypatch.setattr(_sys, "argv", ["run_exp4.py", "--algo", "dqn", "--mode", "smoke", "--cells", "p1_r2", "ref", "p0_r4",
                                       "--budgets", "600", "--out", str(out)])
    R.main()
    d = pd.read_csv(out)
    assert d.cell.tolist()[0] == "ref"                      # ref first although listed second
    vref = d[d.cell == "ref"].v_ref.iloc[0]
    assert (d.v_ref == vref).all()
    assert abs(d[d.cell == "p1_r2"].b.iloc[0] - 2.0 * vref) < 1e-3 and abs(d[d.cell == "p0_r4"].b.iloc[0] - 4.0 * vref) < 1e-3
    assert d[d.cell == "ref"].b.iloc[0] == 0.0
    # resume: a second call does nothing new
    R.main()
    assert len(pd.read_csv(out)) == 3


def test_only_L_cells_are_skipped_for_the_other_lifetime(tmp_path, monkeypatch):
    import sys as _sys, pandas as pd
    import exp4_common as C, run_exp4 as R
    monkeypatch.setattr(C.R2, "train_rho", lambda seed: StubRho())
    out = tmp_path / "o.csv"
    monkeypatch.setattr(_sys, "argv", ["run_exp4.py", "--algo", "dqn", "--mode", "smoke", "--cells", "ref", "p0.5_r0.5",
                                       "--lifetimes", "30", "100", "--budgets", "300", "--out", str(out)])
    R.main()
    d = pd.read_csv(out)
    assert sorted(zip(d.cell, d.L)) == [("p0.5_r0.5", 30), ("ref", 30), ("ref", 100)]
