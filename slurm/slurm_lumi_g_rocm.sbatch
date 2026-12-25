#!/usr/bin/env bash
# LUMI-G (AMD MI250X, ROCm, 64 GB/GCD) Slurm template for Bilge-9B reasoning SFT + GRPO
# Day-1 workflow:
#   1) Run with MODE=smoke (2-3 min) to prove ROCm bf16 + AdamW + Bilge-9B EOS + GRPO
#   2) Switch MODE=train for full long-context <think> SFT + anti-loop GRPO
#SBATCH --job-name=bilge9b-lumi-g
#SBATCH --account=project_REPLACE_ME
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs

MODE="${MODE:-smoke}"              # smoke | train
CONTAINER="${CONTAINER:-/appl/local/containers/sif-images/lumi-pytorch-rocm-latest.sif}"
WORK_DIR="${WORK_DIR:-$PWD}"
OUT_ROOT="${OUT_ROOT:-$WORK_DIR/runs/lumi-g-$SLURM_JOB_ID}"
OPTIM="${OPTIM:-adamw_torch_fused}"  # NO bitsandbytes on AMD MI250X 64GB GCD!

export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export HF_HOME="${SCRATCH:-$WORK_DIR}/hf_cache"
export PYTORCH_HIP_ALLOC_CONF="expandable_segments:True"

RUN_CMD=(singularity exec --rocm -B "$WORK_DIR:$WORK_DIR" "$CONTAINER" python3)

echo "[lumi-g] Step 1: ROCm environment & kernel smoke check..."
"${RUN_CMD[@]}" "$WORK_DIR/scripts/rocm_h100_smoke.py" --out "$OUT_ROOT/env_smoke.json"

SMOKE_FLAG=()
MAX_NEW="${GRPO_MAX_NEW:-2048}"
S2_MAX_LEN="${S2_MAX_LEN:-4096}"
S2_R="${S2_R:-64}"
GRPO_R="${GRPO_R:-64}"
THINK_FLAG=()
if [[ "${REQUIRE_THINK:-0}" == "1" ]]; then
  THINK_FLAG=(--require-think)
fi
if [[ "$MODE" == "smoke" ]]; then
  SMOKE_FLAG=(--smoke)
  MAX_NEW=256
fi

echo "[lumi-g] Step 2: Launching Bilge-9B S2+GRPO (MODE=$MODE OPTIM=$OPTIM S2_MAX_LEN=$S2_MAX_LEN MAX_NEW=$MAX_NEW)..."
"${RUN_CMD[@]}" "$WORK_DIR/scripts/train_s2v2_grpo_v2.py" \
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
  --optim "$OPTIM" \
  --s2-epochs 1.0 \
  --s2-max-length "$S2_MAX_LEN" \
  --s2-r "$S2_R" \
  --grpo-r "$GRPO_R" \
  --grpo-group-size "${GRPO_G:-8}" \
  --grpo-max-new-tokens "$MAX_NEW" \
  --grpo-target-updates "${GRPO_UPDATES:-400}" \
  --grpo-max-prompts "${GRPO_MAX_PROMPTS:-1060}" \
  --grpo-max-wall-sec 18000 \
  "${THINK_FLAG[@]}" \
  "${SMOKE_FLAG[@]}"
