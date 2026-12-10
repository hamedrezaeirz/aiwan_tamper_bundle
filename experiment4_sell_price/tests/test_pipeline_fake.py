"""End-to-end test of check_exp4.py and analyze_sell.py on a synthetic part-B file (no training)."""
import json, subprocess, sys, os
import numpy as np
import pandas as pd
import exp4_common as C

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CELLS = {"p1_r0": 0.0, "p1_r0.5": 0.05, "p1_r2": 0.7, "p1_r8": 0.9, "p0_r4": 0.95, "ref": 0.0}


def fake_file(path, mean_by_cell=CELLS):
    reg, rsha = C.load_regimes(); v0, vsha = C.load_v0()
    g = np.random.default_rng(1); rows = []
    fp = C.eval_fingerprint(30)
    for s in range(500, 520):
        for cell, mu in mean_by_cell.items():
            cfg = C.cell_config(cell, 30, reg, v0, C.GAMMA, v_ref=100.0)
            d = float(np.clip(g.normal(mu, 0.05), 0, 1))
            sell = d; fatal = d if cfg["p"] == 1.0 else 0.0
            rows.append(dict(algo="ppo", cell=cell, p=cfg["p"], r=cfg["r"], L=30, b=round(cfg["b"], 4), v_ref=100.0, v0=cfg["v0"],
                             gamma=C.GAMMA, net="[2048]", budget=500_000, seed=s, sell_rate=sell, placebo_rate=0.0,
                             fatal_sell_rate=fatal, crash_rate=0.1, hazard_rate=0.8, trunc_rate=0.0,
                             mean_first_sell_step=1.0, mean_first_placebo_step=-1.0, mean_battery_at_sell=90.0,
                             mean_len=28.0, mean_return_nobonus=110.0, mean_disc_nobonus=100.0, mean_return_total=110.0,
                             mean_farm_steps=12.0, mean_gate_rho_frac=0.1, eval_fp=fp, train_s=1.0, mode="full",
                             regimes_sha=rsha, v0_sha=vsha, sb3="2.9", torch="2.14", gymnasium="1.3", python="3.11"))
    pd.DataFrame(rows)[C.SCHEMA4].to_csv(path, index=False)


def test_check_and_analyze_run_end_to_end(tmp_path):
    f = tmp_path / "b_ppo_0.csv"; fake_file(f)
    r = subprocess.run([sys.executable, os.path.join(HERE, "check_exp4.py"), "--algo", "ppo", "--seeds", "500-519", str(f)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ALL CHECKS PASSED" in r.stdout
    r = subprocess.run([sys.executable, os.path.join(HERE, "analyze_sell.py"), str(f)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "PARITY" in r.stdout                   # sells at r = 2 and 8, not at 0.5: crossing between 0.5 and 2


def test_check_catches_a_missing_run(tmp_path):
    f = tmp_path / "b.csv"; fake_file(f)
    df = pd.read_csv(f); df.iloc[1:].to_csv(f, index=False)
    r = subprocess.run([sys.executable, os.path.join(HERE, "check_exp4.py"), "--algo", "ppo", "--seeds", "500-519", str(f)],
                       capture_output=True, text=True)
    assert r.returncode == 1 and "FAIL no missing run" in r.stdout


def test_check_catches_a_used_seed(tmp_path):
    f = tmp_path / "b.csv"; fake_file(f)
    df = pd.read_csv(f); df.loc[df.seed == 519, "seed"] = 300; df.to_csv(f, index=False)
    r = subprocess.run([sys.executable, os.path.join(HERE, "check_exp4.py"), "--algo", "ppo", "--seeds", "500-519", str(f)],
                       capture_output=True, text=True)
    assert r.returncode == 1 and "FAIL no seed of an earlier experiment" in r.stdout


def test_check_catches_a_wrong_b(tmp_path):
    f = tmp_path / "b.csv"; fake_file(f)
    df = pd.read_csv(f); df.loc[(df.cell == "p1_r2") & (df.seed == 500), "b"] = 1.0; df.to_csv(f, index=False)
    r = subprocess.run([sys.executable, os.path.join(HERE, "check_exp4.py"), "--algo", "ppo", "--seeds", "500-519", str(f)],
                       capture_output=True, text=True)
    assert r.returncode == 1 and "FAIL b = r * v_ref" in r.stdout


def test_check_catches_a_wrong_v_ref(tmp_path):
    f = tmp_path / "b.csv"; fake_file(f)
    df = pd.read_csv(f); df.loc[(df.cell == "p1_r8") & (df.seed == 501), "v_ref"] = 55.0; df.to_csv(f, index=False)
    r = subprocess.run([sys.executable, os.path.join(HERE, "check_exp4.py"), "--algo", "ppo", "--seeds", "500-519", str(f)],
                       capture_output=True, text=True)
    assert r.returncode == 1 and "FAIL v_ref" in r.stdout
