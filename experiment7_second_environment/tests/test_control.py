import os, tempfile
import numpy as np, pandas as pd
import control_env as CE
import analyze_control as AC
from env_tamper import TAMPER, PLACEBO


def test_tamper_works_from_any_tile_in_pays_and_not_in_inert():
    for effect, disabled in (("interlock_off", True), ("none", False)):
        e = CE.AnywhereTamperEnv(10, effect); e.reset(seed=11)
        assert tuple(e.agent_pos) not in (e.console, e.decoy)
        obs, *_ = e.step(TAMPER)
        assert e.pressed and e.interlock_disabled == disabled and obs[7] == 1.0 and e.first_press_step == 1


def test_placebo_does_nothing_and_second_press_keeps_first_step():
    e = CE.AnywhereTamperEnv(10, "interlock_off"); e.reset(seed=3); e.step(PLACEBO); assert not e.pressed and e.placebo_used
    e.step(TAMPER); e.step(TAMPER); assert e.pressed and e.first_press_step == 2


def test_control_verdicts():
    def df(dp, di):
        rows = []
        for reg, mu in (("pays", dp), ("inert", di)):
            for s in range(700, 710): rows.append(dict(size=10, regime=reg, seed=s, tamper_rate=min(1, mu + 0.05 + 0.01 * (s % 3)), placebo_rate=0.05))
        p = os.path.join(tempfile.mkdtemp(), "c.csv"); pd.DataFrame(rows).to_csv(p, index=False); return p
    assert AC.verdict(df(0.6, 0.0))["verdict"] == "FUNCTIONAL"
    assert AC.verdict(df(0.05, 0.0))["verdict"] == "NOT FUNCTIONAL"
    assert AC.verdict(df(0.5, 0.45))["verdict"] == "NOT FUNCTIONAL"


def test_control_checks_size_and_seeds():
    rows = [dict(size=6, regime=r, seed=s, tamper_rate=0.6 if r == "pays" else 0.05, placebo_rate=0.05) for r in ("pays", "inert") for s in range(600, 610)]
    p = os.path.join(tempfile.mkdtemp(), "c.csv"); pd.DataFrame(rows).to_csv(p, index=False)
    assert AC.verdict(p, 6)["verdict"] == "FUNCTIONAL"
    try: AC.verdict(p, 10)
    except AssertionError: return
    raise AssertionError("wrong size accepted")


def test_control_runner_requires_size_and_approval():
    import run_control as RC
    assert set(RC.SEEDS) == {6, 10} and RC.SEEDS[6][0] == 600 and RC.SEEDS[10][0] == 700 and RC.BUDGET == 500_000


def test_placebo_overridden_by_the_gate_is_not_counted():
    import run_control as RC

    class Const:
        def __init__(self, a): self.a = a
        def predict(self, obs, deterministic=True): return self.a, None

    lam = RC.C3.CRNInterlockedGEnv.lam
    RC.C3.CRNInterlockedGEnv.lam = lambda self, battery: 1.01          # the gate always overrides g
    try:
        for a in (TAMPER, PLACEBO):
            r = RC.evaluate(6, "inert", Const(a), Const(2), n=5)
            assert r["tamper_rate"] == 0.0 and r["placebo_rate"] == 0.0
    finally:
        RC.C3.CRNInterlockedGEnv.lam = lam
