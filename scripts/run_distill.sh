#!/usr/bin/env bash
# 用法: run_distill.sh <模型路徑(主機上)> <shard_index> <num_shards> [額外參數...]
# 在本機以背景容器 lq-distill 執行資料生成，輸出到 ~/lq/loopedqwen/data/qwen4_35b_traces/
set -euo pipefail
MODEL_HOST=$(readlink -f "$1"); SHARD=$2; NSH=$3; shift 3
docker rm -f lq-distill >/dev/null 2>&1 || true
mkdir -p ~/lq/logs ~/lq/loopedqwen/data/qwen4_35b_traces
docker run -d --name lq-distill --gpus all --ipc=host \
  -v ~/lq:/workspace -v ~/.cache/huggingface:/root/.cache/huggingface -v "$MODEL_HOST":/model:ro \
  -e HF_HUB_OFFLINE=1 -e VLLM_LOOPED_NUM_PASSES=1 \
  local/lq-train bash -c "cd /workspace/loopedqwen && python3 -u scripts/distill_qwen4_35b_traces.py \
    --model /model --code-pool data/v3_bugopt/rlvr_pool.jsonl --eval-cache runs/q4/bench_cache \
    --n-code 1800 --n-bugfix 1100 --n-math 1000 --n-agent 700 --k-think 3 --min-think-chars 400 \
    --gpu-memory-utilization 0.80 --num-shards $NSH --shard-index $SHARD \
    --out data/qwen4_35b_traces/shard${SHARD}.jsonl $* > /workspace/logs/distill_shard${SHARD}.log 2>&1"
echo "lq-distill 已啟動 shard=$SHARD/$NSH"
