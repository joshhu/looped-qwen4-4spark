#!/usr/bin/env bash
# 用法: run_anchors.sh <模型路徑>   合併 traces -> 切分 rows -> 產生 boundary-12 anchors
set -euo pipefail
M=$(readlink -f "$1")
docker rm -f lq-anchors >/dev/null 2>&1 || true
docker run -d --name lq-anchors --gpus all --ipc=host -v ~/lq:/workspace -v "$M":/model:ro -e HF_HUB_OFFLINE=1 \
  local/lq-train bash -c "set -e; cd /workspace/loopedqwen
  python3 -u scripts/build_qwen4_anchor_rows.py --model-path /model \
    --traces-jsonl data/qwen4_35b_traces/sft_verified_qwen4_35b.jsonl \
    --out-jsonl /workspace/q4_rows.jsonl --max-seq-len 8192
  python3 -u /workspace/loopedqwen-next/scripts/produce_fp8_anchors.py --model-path /model \
    --rows-jsonl /workspace/q4_rows.jsonl --anchor-store /workspace/anchors_q4_b12 \
    --core-start 12 --max-seq-len 8192" > /dev/null
echo "lq-anchors 已啟動（記錄: docker logs lq-anchors）"
