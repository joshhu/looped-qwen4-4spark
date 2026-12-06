#!/usr/bin/env bash
# 用法: run_train.sh <模型路徑> <輸出目錄名> [額外參數...]   例: run_train.sh ~/models/Qwen4-35B-A3B-FP8 sft
#       對照組: run_train.sh ~/models/Qwen4-35B-A3B-FP8 control --control-t1
#       預檢:   run_train.sh ~/models/Qwen4-35B-A3B-FP8 gate --run-h200-gate --steps 1
set -euo pipefail
M=$(readlink -f "$1"); NAME=$2; shift 2
docker rm -f lq-train-$NAME >/dev/null 2>&1 || true
mkdir -p ~/lq/runs/$NAME ~/lq/logs
docker run -d --name lq-train-$NAME --gpus all --ipc=host -v ~/lq:/workspace -v "$M":/model:ro -e HF_HUB_OFFLINE=1 \
  local/lq-train bash -c "python3 -u /workspace/loopedqwen-next/scripts/train_fp8_sft.py \
  --model-path /model --anchor-store /workspace/anchors_q4_b12 --out-dir /workspace/runs/$NAME \
  --core-start 12 --core-end 28 --mixer-layers 15,19,23,27 --mixer-source core_exit \
  --coda-lora-layers 8 --gate-lora-rank 16 --delta-rms-match --freeze-lora-steps 60 --steps 240 \
  --pack-len 8192 --grad-accum 4 --lr 1.0e-4 --lora-lr 2.5e-5 --gate-lr-mult 12.0 --warmup-steps 15 \
  --anchor-dropout 0.20 --lam-kl 0.18 --lam-stop 0.04 --ret-frac 0.22 --train-passes 2,3 \
  --pin-layers all --eval-every 40 --abort-check-step 60 --abort-min-loop-gain 0.001 $* \
  > /workspace/logs/train_$NAME.log 2>&1" > /dev/null
echo "lq-train-$NAME 已啟動（記錄: ~/lq/logs/train_$NAME.log）"
