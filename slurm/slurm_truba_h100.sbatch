#!/usr/bin/env bash
# TRUBA kolyoz-cuda (NVIDIA H100 80 GB, 16 CPU cores / GPU) Slurm template for Bilge-9B
# Usage:
#   MODE=smoke sbatch operator/slurm_truba_h100.sbatch
#   MODE=train REQUIRE_THINK=1 sbatch operator/slurm_truba_h100.sbatch
#SBATCH --job-name=bilge9b-truba-h100
#SBATCH --partition=kolyoz-cuda
#SBATCH --account=REPLACE_ME
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs

MODE="${MODE:-smoke}"
WORK_DIR="${WORK_DIR:-$PWD}"
OUT_ROOT="${OUT_ROOT:-$WORK_DIR/runs/truba-h100-$SLURM_JOB_ID}"
VENV_PY="${VENV_PY:-python3}"

export TOKENIZERS_PARALLELISM=false
export HF_HOME="${SCRATCH:-$WORK_DIR}/hf_cache"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

echo "[truba-h100] Step 1: H100 environment & kernel smoke check..."
"$VENV_PY" "$WORK_DIR/scripts/rocm_h100_smoke.py" --out "$OUT_ROOT/env_smoke.json"

SMOKE_FLAG=()
MAX_NEW="${GRPO_MAX_NEW:-2048}"
S2_MAX_LEN="${S2_MAX_LEN:-4096}"
THINK_FLAG=()
if [[ "${REQUIRE_THINK:-0}" == "1" ]]; then
  THINK_FLAG=(--require-think)
fi
if [[ "$MODE" == "smoke" ]]; then
  SMOKE_FLAG=(--smoke)
  MAX_NEW=256
fi

echo "[truba-h100] Step 2: Launching Bilge-9B S2+GRPO (MODE=$MODE S2_MAX_LEN=$S2_MAX_LEN MAX_NEW=$MAX_NEW)..."
"$VENV_PY" "$WORK_DIR/scripts/train_s2v2_grpo_v2.py" \
  --s1-adapter "$WORK_DIR/runs/bilge-full-s1s2-grpo-l4/stage1" \
  --s2-train "$WORK_DIR/data/stage2_v3/stage2_v3_train.jsonl" \
  --s2-val "$WORK_DIR/data/stage2_v2/stage2_v2_val.jsonl" \
  --rlvr-prompts "$WORK_DIR/data/stage3_rlvr_v2/rlvr_v2_prompts.jsonl" \
  --template "$WORK_DIR/templates/bilge_chat_template.jinja" \
  --out-root "$OUT_ROOT" \
  --content-dir "$OUT_ROOT/tarballs" \
  --eval-zonay "$WORK_DIR/data/stage0/zonay_val_50.jsonl" \
  --eval-gsm "$WORK_DIR/data/eval_bench/gsm8k_tr_test.jsonl" \
  --eval-textile "$WORK_DIR/data/clean_v1/eval_clean_24.jsonl" \
  --eval-vg-id "$WORK_DIR/data/verified_v1/vg_val_id.jsonl" \
  --eval-vg-ood "$WORK_DIR/data/verified_v1/vg_val_ood.jsonl" \
  --optim adamw_torch_fused \
  --s2-epochs 1.0 \
  --s2-max-length "$S2_MAX_LEN" \
  --s2-r "${S2_R:-128}" \
  --grpo-r "${GRPO_R:-64}" \
  --grpo-group-size "${GRPO_G:-8}" \
  --grpo-max-new-tokens "$MAX_NEW" \
  --grpo-target-updates "${GRPO_UPDATES:-500}" \
  --grpo-max-prompts "${GRPO_MAX_PROMPTS:-1060}" \
  --grpo-max-wall-sec 24000 \
  "${THINK_FLAG[@]}" \
  "${SMOKE_FLAG[@]}"
