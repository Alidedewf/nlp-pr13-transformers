#!/usr/bin/env bash
# Все эксперименты частей B и C (две параллельные цепочки по 3 потока).
cd "$(dirname "$0")"
chain1() {
  python -W ignore train_simple.py --tag base   --threads 3
  python -W ignore train_simple.py --tag learn  --pos learn --threads 3
  python -W ignore train_simple.py --tag h1     --heads 1 --threads 3
  python -W ignore train_simple.py --tag h2     --heads 2 --threads 3
  python -W ignore train_simple.py --tag h8     --heads 8 --threads 3
}
chain2() {
  python -W ignore train_simple.py --tag noreg  --dropout 0 --wd 0 --threads 3
  python -W ignore train_simple.py --tag reg    --dropout 0.3 --wd 0.1 --threads 3
  python -W ignore train_simple.py --tag cosine --sched cosine --threads 3
  python -W ignore train_simple.py --tag large  --d_model 256 --layers 4 --d_ff 512 --threads 3
}
chain1 > results/chain1_log.txt 2>&1 &
chain2 > results/chain2_log.txt 2>&1 &
wait
echo ALL_DONE
