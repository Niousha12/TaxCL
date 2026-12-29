#!/usr/bin/env bash
# Reproduce Table 1 of arXiv:2406.06848 on CIFAR-100 (one seed):
#   alpha=0.5  SupCon + TaxCL combined (paper 74.90%)
#   alpha=0.0  SupCon                  (paper 74.06%)
#   alpha=1.0  TaxCL alone             (paper 74.43%)
# Each run: 400-epoch pre-training -> 100-epoch linear eval -> CIFAR-100 test accuracy.
# Re-running the script skips finished stages and auto-resumes an interrupted pre-training.
#
# Usage: bash scripts/reproduce_cifar100.sh [seed] [alphas...]
#   e.g. bash scripts/reproduce_cifar100.sh 5 0.5 0.0 1.0
# Testing only: PRE_EPOCHS, LIN_EPOCHS, EXTRA (extra hydra overrides) and TAG override the defaults.
set -euo pipefail

cd "$(dirname "$0")/.."
SEED="${1:-5}"
if [[ $# -gt 1 ]]; then ALPHAS=("${@:2}"); else ALPHAS=(0.5 0.0 1.0); fi
PRE_EPOCHS="${PRE_EPOCHS:-400}"
LIN_EPOCHS="${LIN_EPOCHS:-100}"
read -r -a EXTRA_ARGS <<< "${EXTRA:-}"
TAG="${TAG:-}"

PY=.venv/bin/python
OUT=trained_models/repro_cifar100_seed${SEED}${TAG}
mkdir -p "$OUT"
RESULTS="$OUT/results.tsv"
[[ -f "$RESULTS" ]] || printf "alpha\tseed\ttop1\ttop5\tpretrain_ckpt\tlinear_ckpt\n" > "$RESULTS"

# ---- provenance: exactly what code / packages / hardware produced these numbers ----
{
  echo "date: $(date -Is)"
  echo "git_commit: $(git rev-parse HEAD)"
  echo "python: $($PY --version 2>&1)"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | sed 's/^/gpu: /'
} > "$OUT/provenance.txt"
git diff HEAD > "$OUT/code.diff"
tar czf "$OUT/untracked_code.tgz" $(git ls-files --others --exclude-standard -- solo scripts tests main_*.py) 2>/dev/null || true
$PY -m pip freeze > "$OUT/pip_freeze.txt"

for A in "${ALPHAS[@]}"; do
  NAME="taxcl-cifar100-alpha${A}-seed${SEED}${TAG}"
  PRE_DIR="trained_models/taxcl/${NAME}"
  PRE_CKPT="${PRE_DIR}/${NAME}_$((PRE_EPOCHS - 1)).ckpt"
  LIN_NAME="${NAME}-linear"
  LIN_CKPT="trained_models/taxcl/${LIN_NAME}/${LIN_NAME}_$((LIN_EPOCHS - 1)).ckpt"

  if grep -q "^${A}	${SEED}	" "$RESULTS"; then
    echo "[$(date -Is)] alpha=${A}: already in results, skipping"; continue
  fi

  if [[ ! -f "$PRE_CKPT" ]]; then
    echo "[$(date -Is)] alpha=${A}: pre-training -> $OUT/${NAME}.pretrain.log"
    $PY -W ignore main_pretrain.py --config-path scripts/pretrain/cifar --config-name taxcl.yaml \
      name="$NAME" seed="$SEED" method_kwargs.alpha="$A" max_epochs="$PRE_EPOCHS" "${EXTRA_ARGS[@]}" > "$OUT/${NAME}.pretrain.log" 2>&1
  fi
  [[ -f "$PRE_CKPT" ]] || { echo "missing $PRE_CKPT, see $OUT/${NAME}.pretrain.log"; exit 1; }

  if [[ ! -f "$LIN_CKPT" ]]; then
    echo "[$(date -Is)] alpha=${A}: linear eval -> $OUT/${NAME}.linear.log"
    $PY -W ignore main_linear.py --config-path scripts/linear/cifar --config-name taxcl.yaml \
      name="$LIN_NAME" seed="$SEED" pretrained_feature_extractor="$PRE_CKPT" \
      max_epochs="$LIN_EPOCHS" "${EXTRA_ARGS[@]}" > "$OUT/${NAME}.linear.log" 2>&1
  fi
  [[ -f "$LIN_CKPT" ]] || { echo "missing $LIN_CKPT, see $OUT/${NAME}.linear.log"; exit 1; }

  RES=$($PY -W ignore scripts/utils/eval_linear_ckpt.py "$LIN_CKPT" 2>/dev/null | tail -1)
  TOP1=$($PY -c "import json,sys; print(round(json.loads(sys.argv[1])['top1'], 2))" "$RES")
  TOP5=$($PY -c "import json,sys; print(round(json.loads(sys.argv[1])['top5'], 2))" "$RES")
  printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$A" "$SEED" "$TOP1" "$TOP5" "$PRE_CKPT" "$LIN_CKPT" >> "$RESULTS"
  echo "[$(date -Is)] alpha=${A}: top1=${TOP1} top5=${TOP5}"
done

echo "[$(date -Is)] done"; column -t -s $'\t' "$RESULTS"
