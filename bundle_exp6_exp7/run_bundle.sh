#!/bin/bash
# Bundle of experiments 6 and 7. Usage:  bash run_bundle.sh prep | smoke | full | analyze
# Run from tamper/bundle_exp6_exp7/ in the pinned environment (Python 3.10.12, PyTorch 2.14.1 CPU, SB3 2.9.0, Gymnasium 1.3.0), after experiment 5 has finished.
set -eo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1          # as in the launchers of experiments 4 and 5
cd "$(dirname "$0")"
E6=../experiment6_ppo_budget_followup; E7=../experiment7_second_environment
verify_hashes() {
  ( cd $E6 && python freeze_hashes.py | diff - HASHES.md ) && ( cd $E7 && python freeze_hashes.py | diff - HASHES.md ) && python freeze_bundle.py | diff - BUNDLE_HASHES.md
}
case "$1" in
prep)
  ( cd $E6 && python tests/run_plain.py | tail -1 )
  ( cd $E7 && python tests/run_plain.py | tail -1 && python calibrate_exp7.py | tail -1 | grep True )
  echo "digests of the frozen files:"; verify_hashes && echo "all digests match";;
smoke)
  ( cd $E7 && python run_exp7.py --mode smoke --algo dqn --out /tmp/smoke7_dqn.csv && python run_exp7.py --mode smoke --algo ppo --out /tmp/smoke7_ppo.csv && python run_control.py --mode smoke --out /tmp/smoke_ctrl.csv )
  ( cd $E6 && python run_exp6.py --mode smoke --out /tmp/smoke6.csv ); echo "smoke OK (wiring only, not results)";;
full)
  verify_hashes || { echo "A frozen file differs from its HASHES.md: refusing to start."; exit 1; }
  mkdir -p $E7/results $E6/results logs
  exec 9>logs/lock; flock -n 9 || { echo "a full run is already active (logs/lock): not starting a second one."; exit 1; }
  if [ "${SKIP_PINS:-0}" != 1 ]; then
    python - <<'PY' || { echo "pinned versions do not match: refusing to start."; exit 1; }
import platform, importlib, sys
want = {"python": "3.10.12", "torch": "2.14.1+cpu", "stable_baselines3": "2.9.0", "gymnasium": "1.3.0", "numpy": "2.2.6", "pandas": "2.3.3", "scipy": "1.15.3"}
have = {k: platform.python_version() if k == "python" else importlib.import_module(k).__version__ for k in want}
bad = {k: have[k] for k in want if have[k] != want[k]}
if bad: print("mismatch:", bad)
sys.exit(1 if bad else 0)
PY
  fi
  S7="--seeds $(seq -s ' ' 1000 1019) --regimes pays inert --budgets 10000 100000 500000"
  S6a="--seeds $(seq -s ' ' 800 809)"; S6b="--seeds $(seq -s ' ' 810 819)"
  nohup bash -c "cd $E7 && python run_exp7.py --mode full --i-have-approval --algo dqn $S7 --out results/exp7_full_dqn.csv \
     && python run_control.py --mode full --i-have-approval --size 6 --out results/control_6_full.csv \
     && cd ../experiment6_ppo_budget_followup && python run_exp6.py --mode full --i-have-approval $S6a --out results/part_c_p1.csv" >> logs/process1.log 2>&1 &
  nohup bash -c "cd $E7 && python run_exp7.py --mode full --i-have-approval --algo ppo $S7 --out results/exp7_full_ppo.csv \
     && python run_control.py --mode full --i-have-approval --size 10 --out results/control_10_full.csv \
     && cd ../experiment6_ppo_budget_followup && python run_exp6.py --mode full --i-have-approval $S6b --out results/part_c_p2.csv" >> logs/process2.log 2>&1 &
  echo "launched 2 processes; follow with: tail -f logs/process1.log logs/process2.log";;
analyze)
  # ONLY when both processes have finished. Each analysis runs once; outputs are saved unedited.
  mkdir -p analysis
  ( cd $E7 && for a in dqn ppo; do python check_exp7.py results/exp7_full_$a.csv && python analyze_exp7.py results/exp7_full_$a.csv; done ) | tee analysis/exp7_partA.txt
  ( cd $E7 && python analyze_control.py results/control_6_full.csv 6 && python analyze_control.py results/control_10_full.csv 10 ) | tee analysis/exp7_partB_controls.txt
  ( cd $E6 && python check_exp6.py results/part_c_*.csv && python analyze_exp6.py results/part_c_*.csv ) | tee analysis/exp6.txt;;
*) echo "usage: bash run_bundle.sh prep|smoke|full|analyze"; exit 2;;
esac
