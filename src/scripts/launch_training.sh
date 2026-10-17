#!/usr/bin/env bash
# Fan arm x seed training runs over the GPUs: PER_GPU runs share each card (48 GB is plenty).
#   RUN=chunk1 GPUS=4 PER_GPU=2 STEPS=3000 src/scripts/launch_training.sh
set -euo pipefail
RUN=${RUN:-chunk1}; STATE=${STATE:-video}; GPUS=${GPUS:-4}; PER_GPU=${PER_GPU:-2}
STEPS=${STEPS:-3000}; SEEDS=${SEEDS:-"0 1 2"}; ARMS=${ARMS:-"random filter_only balance_only curated"}
LOADER=${LOADER_WORKERS:-6}
mkdir -p logs
slots=$((GPUS * PER_GPU)); i=0; pids=()
for seed in $SEEDS; do
  for arm in $ARMS; do
    out="results/${RUN}/runs/${arm}_${STATE}_s${seed}.json"
    if [[ -f "$out" ]]; then echo "skip $arm s$seed (done)"; continue; fi
    gpu=$((i % GPUS))
    echo "launch $arm seed $seed on GPU $gpu"
    CUDA_VISIBLE_DEVICES=$gpu python src/main.py train --run "$RUN" --state "$STATE" --arm "$arm" \
      --seed "$seed" --steps "$STEPS" --loader-workers "$LOADER" > "logs/${RUN}_${arm}_s${seed}.log" 2>&1 &
    pids+=($!); i=$((i + 1))
    if (( ${#pids[@]} >= slots )); then wait "${pids[0]}"; pids=("${pids[@]:1}"); fi
  done
done
wait
echo "all training runs finished"
