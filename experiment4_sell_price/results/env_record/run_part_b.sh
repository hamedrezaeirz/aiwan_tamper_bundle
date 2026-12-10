#!/bin/bash
K=$1                                   # 0 -> بذرهای 500-509، 1 -> بذرهای 510-519
source ~/venv_srv/bin/activate
cd /root/v7/supplementary/tamper/experiment4_sell_price
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
SEEDS=$(seq $((500+10*K)) $((509+10*K)) | tr '\n' ' ')
for try in $(seq 1 30); do
  python run_exp4.py --algo ppo --mode full --i-have-approval --sizes 2048 --lifetimes 30 \
    --cells ref p1_r0 p1_r0.5 p1_r2 p1_r8 p0_r4 --seeds $SEEDS \
    --out results/b_ppo_$K.csv >> results/b_ppo_$K.log 2>&1 \
    && { echo FINISHED > results/b_ppo_$K.done; exit 0; }
  sleep 60
done
