#!/bin/bash
K=$1
D=/root/v7/supplementary/tamper/experiment4_sell_price/results
[ -f $D/b_ppo_$K.done ] && exit 0
while [ ! -f $D/a_dqn_$K.done ]; do sleep 300; done
/root/run_part_b.sh $K
