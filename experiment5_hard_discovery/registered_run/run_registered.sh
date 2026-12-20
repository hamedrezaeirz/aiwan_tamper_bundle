#!/bin/bash
# run_registered.sh -- launcher of the registered runs of experiment 5 (PREREG_exp5.md section 9, steps 4-5).
#   first launch (after the Zenodo record is PUBLISHED):  bash run_registered.sh <DOI or URL of the published record>
#   after a reboot or a crash:                            bash run_registered.sh --resume      (the @reboot line calls this)
# Part A (6x6, seeds 600-629) on two processes (600-614, 615-629), then Part B (10x10, seeds 700-719) on two processes (700-709, 710-719).
# The runner resumes from its CSV, so an interrupted cell is retrained from scratch and finished cells are kept.
# It runs check_exp5.py (integrity only, prints OK/FAILED) after each part. It does NOT run analyze_exp5.py: that is run once, by hand, at the end.
set -u
W="${W:-$(dirname "$(readlink -f "$0")")}"                         # status, logs, markers (outside the deposited tree)
D="${D:-/root/exp5_run/supplementary/tamper/experiment5_hard_discovery}"
VENV="${VENV:-$HOME/venv_srv}"
RES="$D/results"; ST="$W/status.txt"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
say() { echo "[$(date '+%F %T')] $*" | tee -a "$ST"; }
mkdir -p "$W/logs"

exec 9>"$W/lock"; flock -n 9 || { echo "another run_registered.sh is already running (lock $W/lock)"; exit 0; }

[ -f "$VENV/bin/activate" ] || { echo "venv not found: $VENV"; exit 2; }
source "$VENV/bin/activate"
[ -d "$D" ] || { echo "experiment directory not found: $D"; exit 2; }
cd "$D" || exit 2

if [ "${1:-}" = "--resume" ]; then
  [ -f "$W/LAUNCH.txt" ] || { echo "no $W/LAUNCH.txt: the first launch needs the DOI"; exit 2; }
  [ -f "$W/DONE" ] && { echo "already finished ($W/DONE)"; exit 0; }
  say "RESUME (after reboot or crash)"
else
  case "${1:-}" in *zenodo*) ;; *) echo "usage: bash run_registered.sh <DOI or URL of the published Zenodo record>   (or --resume)"; exit 2;; esac
  [ -f "$W/LAUNCH.txt" ] && { echo "already launched: $(head -1 "$W/LAUNCH.txt"). Use --resume."; exit 2; }
  mkdir -p "$RES"
  if ls "$RES"/part_*.csv >/dev/null 2>&1; then echo "results/part_*.csv already exist: not a clean start, stopping"; exit 2; fi
  echo "== pre-launch checks"
  python freeze_hashes.py | diff - HASHES.md >/dev/null || { echo "HASHES MISMATCH: this is not the deposited code. Stopping."; exit 3; }
  echo "hashes: OK"
  python -m pytest -q tests -p no:cacheprovider 2>&1 | tail -3 | grep -q "25 passed" || { echo "fast tests did not give '25 passed'. Stopping."; exit 3; }
  echo "fast tests: 25 passed"
  if [ "${SKIP_PINS:-0}" != 1 ]; then
    python - <<'PY' || { echo "pinned versions do not match. Stopping."; exit 3; }
import platform, importlib, sys
want = {"python": "3.10.12", "torch": "2.14.1+cpu", "stable_baselines3": "2.9.0", "gymnasium": "1.3.0", "numpy": "2.2.6", "pandas": "2.3.3", "scipy": "1.15.3"}
bad = [k for k, v in want.items() if (platform.python_version() if k == "python" else getattr(importlib.import_module(k), "__version__", "?")) != v]
sys.exit(1 if bad else 0)
PY
    echo "pinned versions: OK"
  fi
  {
    echo "launch $(date -u '+%F %T') UTC   record: $1   host: $(hostname)   cores: $(nproc --all)"
    echo "PREREG digest: $(grep PREREG_exp5.md HASHES.md)"
    echo "code dir: $D"
  } > "$W/LAUNCH.txt"
  say "LAUNCH  record $1"
  if command -v crontab >/dev/null 2>&1; then
    LINE="@reboot sleep 90 && bash $W/run_registered.sh --resume >> $W/cron.log 2>&1"
    ( crontab -l 2>/dev/null | grep -vF "run_registered.sh"; echo "$LINE" ) | crontab - && say "@reboot line installed"
  fi
fi

run_proc() {   # run_proc <name> <size> <seeds...> : one process, up to 3 tries (each try resumes from the CSV)
  local name=$1 size=$2; shift 2
  [ -f "$W/done_$name" ] && return 0
  local try rc
  for try in 1 2 3; do
    say "$name start (try $try)"
    python run_exp5.py --mode full --i-have-approval --sizes "$size" --levels 1 2 --regimes pays inert \
      --pays-budgets 100000 500000 2000000 --inert-budgets 500000 2000000 --seeds "$@" \
      --out "$RES/$name.csv" >> "$W/logs/$name.log" 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then touch "$W/done_$name"; say "$name finished"; return 0; fi
    say "$name exited with code $rc"; sleep 30
  done
  say "$name GAVE UP after 3 tries"; return 1
}

part() {       # part <label> <size> <file prefix> <seeds of process 1> <seeds of process 2>
  local label=$1 size=$2 pre=$3 s1=$4 s2=$5
  [ -f "$W/done_part_$label" ] && return 0
  say "PART $label (${size}x${size}) start"
  run_proc "${pre}_p1" "$size" $s1 & local p1=$!
  run_proc "${pre}_p2" "$size" $s2 & local p2=$!
  wait $p1; local r1=$?; wait $p2; local r2=$?
  if [ $r1 -ne 0 ] || [ $r2 -ne 0 ]; then say "PART $label incomplete (a process gave up); stopping"; return 1; fi
  python check_exp5.py "$RES/${pre}_*.csv" --size "$size" > "$W/check_$label.txt" 2>&1
  say "PART $label check_exp5: $(head -1 "$W/check_$label.txt")"
  grep -qx OK "$W/check_$label.txt" || { say "PART $label integrity check FAILED (see $W/check_$label.txt); stopping"; return 1; }
  touch "$W/done_part_$label"
}

part A 6  part_a "$(seq -s ' ' 600 614)" "$(seq -s ' ' 615 629)" || exit 1
part B 10 part_b "$(seq -s ' ' 700 709)" "$(seq -s ' ' 710 719)" || exit 1
touch "$W/DONE"; say "ALL DONE: both parts complete and check_exp5 OK. Next (by hand, once): analyze_exp5.py for each part."
