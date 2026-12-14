#!/bin/bash
# Local "does it show promise" runs on the emulated 4-node cluster (seed 0 unless SEEDS
# is set). About 1 hour per seed. Results: traces/sweep-promise/<regime>-s<seed>/report.txt;
# aggregate with: uv run python scripts/place_summary.py traces/sweep-promise
set -u
cd "$(dirname "$0")/.."
OUT=traces/sweep-promise
SEEDS="${SEEDS:-0}"
CPU="--mix build=0.5,debug=0.25,chat=0.25 --token-scale 0.5 --max-num-seqs 8 --burst-s 2.0 --overcommit 1.5"
for seed in $SEEDS; do
  # 1. Data locality with a slower link (0.25 Gb/s, e.g. a shared or cross-rack link):
  #    each missing 300 MB dataset costs ~10 s to stage.
  uv run python scripts/place_bench.py --sessions 40 --rate 0.8 --seed $seed \
    --mix build=0.3,debug=0.15,chat=0.15,scan=0.4 --datasets 4 --dataset-mb 300 \
    --dataset-cache-mb 400 --link-gbps 0.25 --overcommit 1.5 \
    --policies least_load,central_fifo,regal_nodata,regal --out $OUT/dataslow-s$seed
  # 2. Inference-bound with a tighter GPU-demand budget (1.4 matches the old cap's
  #    effective slots), against the session cap.
  uv run python scripts/place_bench.py --sessions 40 --rate 0.8 --seed $seed --gpu-overcommit 1.4 \
    --mix build=0.35,debug=0.30,chat=0.35 \
    --policies least_load,central_fifo,regal_sesscap,regal --out $OUT/gpu08-s$seed
  # 3. CPU-overloaded (the regime where GPU-demand admission paid off).
  uv run python scripts/place_bench.py --sessions 40 --rate 0.9 --seed $seed $CPU \
    --policies least_load,central_fifo,regal_sesscap,regal --out $OUT/cpu09-s$seed
  # 4. Short, spiky CPU bursts: does D1's in-flight prediction help placement?
  uv run python scripts/place_bench.py --sessions 40 --rate 1.4 --seed $seed \
    --mix spiky=0.5,debug=0.25,chat=0.25 --token-scale 0.5 --max-num-seqs 8 --overcommit 1.5 \
    --policies least_load,regal_nod1,regal --out $OUT/spiky14-s$seed
done
echo SWEEP DONE
