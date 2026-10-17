#!/usr/bin/env bash
# Fan arm x seed training runs over the GPUs: PER_GPU runs share each card (48 GB is plenty).
#   RUN=chunk1 GPUS=4 PER_GPU=2 STEPS=3000 src/scripts/launch_training.sh
# Finished runs (results JSON present) are skipped, so re-running only redoes failed/missing ones.
# One failed run never stops the others; failures are listed (with log tails) at the end.
set -uo pipefail
# The container runs as the host UID, which has no /etc/passwd entry in the image. torch asks for the
# username when it builds its compile-cache path (getpass.getuser -> KeyError); give it one.
export USER=${USER:-kdrive} LOGNAME=${LOGNAME:-kdrive}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-/tmp/torchinductor}
RUN=${RUN:-chunk1}; STATE=${STATE:-video}; GPUS=${GPUS:-4}; PER_GPU=${PER_GPU:-2}
STEPS=${STEPS:-3000}; SEEDS=${SEEDS:-"0 1 2"}; ARMS=${ARMS:-"random filter_only balance_only curated"}
LOADER=${LOADER_WORKERS:-6}
mkdir -p logs
# Fail fast instead of silently training on the CPU, and never schedule onto GPUs that don't exist.
visible=$(python -c "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)" 2>/dev/null || echo 0)
python -c "import torch; print(f'torch {torch.__version__} cuda {torch.version.cuda} gpus visible: {torch.cuda.device_count()}')"
if (( visible == 0 )); then echo "No GPU visible to torch inside the container; not starting training."; exit 1; fi
if (( GPUS > visible )); then
  echo "GPUS=$GPUS requested but only $visible visible in the container: using $visible."
  GPUS=$visible
fi
slots=$((GPUS * PER_GPU)); i=0
declare -A name_of=()
failed=()

reap_one() {   # wait for any one run to finish and record its outcome
  local pid
  wait -n -p pid
  local code=$?
  if (( code != 0 )); then failed+=("${name_of[$pid]} (exit $code)"); fi
  echo "finished ${name_of[$pid]} (exit $code)"
  unset "name_of[$pid]"
}

for seed in $SEEDS; do
  for arm in $ARMS; do
    out="results/${RUN}/runs/${arm}_${STATE}_s${seed}.json"
    if [[ -f "$out" ]]; then echo "skip $arm s$seed (done)"; continue; fi
    while (( ${#name_of[@]} >= slots )); do reap_one; done
    gpu=$((i % GPUS))
    log="logs/${RUN}_${arm}_s${seed}.log"
    echo "launch $arm seed $seed on GPU $gpu -> $log"
    CUDA_VISIBLE_DEVICES=$gpu python src/main.py train --run "$RUN" --state "$STATE" --arm "$arm" \
      --seed "$seed" --steps "$STEPS" --loader-workers "$LOADER" --device cuda > "$log" 2>&1 &
    name_of[$!]="${arm}_s${seed}"
    i=$((i + 1))
  done
done
while (( ${#name_of[@]} > 0 )); do reap_one; done

if (( ${#failed[@]} )); then
  echo "FAILED runs: ${failed[*]}"
  for f in "${failed[@]}"; do
    n=${f%% *}
    echo "----- logs/${RUN}_${n}.log (last 25 lines)"
    tail -25 "logs/${RUN}_${n}.log"
  done
  exit 1
fi
echo "all training runs finished"
