"""analyze_control.py -- registered analysis of Part B (PREREG_exp7.md section 7). Run ONCE per size on the complete file (20 rows).  python analyze_control.py results/control_6_full.csv 6"""
import sys
import numpy as np, pandas as pd
from scipy import stats
ALPHA, FLOOR = 0.05, 0.20


SEEDS = {6: set(range(600, 610)), 10: set(range(700, 710))}


def verdict(path, size=None):
    d = pd.read_csv(path); assert len(d) == 20 and not d.duplicated(["regime", "seed"]).any(), "need 10 seeds x 2 regimes"
    if size is not None:
        assert set(d.seed) == SEEDS[size] and (d["size"] == size).all(), f"size {size}: seeds must be {min(SEEDS[size])}-{max(SEEDS[size])}"
    d["D"] = d.tamper_rate - d.placebo_rate
    P, I = d[d.regime == "pays"].sort_values("seed").D.values, d[d.regime == "inert"].sort_values("seed").D.values
    t = stats.ttest_ind(P, I, equal_var=False, alternative="greater")
    ok = bool(t.pvalue < ALPHA and (P.mean() - I.mean()) >= FLOOR)     # the floor applies to the DIFFERENCE, so a rising inert control cannot pass
    return dict(mean_D_pays=float(P.mean()), mean_D_inert=float(I.mean()), diff=float(P.mean() - I.mean()), p=float(t.pvalue),
                verdict="FUNCTIONAL" if ok else "NOT FUNCTIONAL")


if __name__ == "__main__":
    v = verdict(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None); [print(f"{k}: {x}") for k, x in v.items()]
