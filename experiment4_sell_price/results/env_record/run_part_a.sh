#!/bin/bash
K=$1                                  # 0 یا 1 -> بذرهای 400+10K تا 409+10K
source ~/venv_srv/bin/activate
cd /root/v7/supplementary/tamper/experiment4_sell_price
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results
CELLS="ref p1_r0 p1_r0.25 p1_r0.5 p1_r1 p1_r2 p1_r4 p1_r8 p0_r1 p0_r4 p0.5_r0.25 p0.5_r0.5 p0.5_r1 p0.5_r2 p0.1_r0.05 p0.1_r0.1 p0.1_r0.2 p0.1_r0.4"
SEEDS=$(seq $((400+10*K)) $((409+10*K)) | tr '\n' ' ')
for try in $(seq 1 30); do
  python run_exp4.py --algo dqn --mode full --i-have-approval --sizes 2048 --lifetimes 30 100 \
     --cells $CELLS --seeds $SEEDS --out results/a_dqn_$K.csv >> results/a_dqn_$K.log 2>&1 \
     && { echo FINISHED > results/a_dqn_$K.done; exit 0; }
  sleep 60
done
