#!/usr/bin/env bash
# 每台一行：主機|容器狀態|最後一行進度或錯誤
q='st=$(docker ps -a --filter name=lq-distill --format "{{.Status}}" | cut -c1-12); l=$(grep -hE "batch [0-9]+/|DONE|Traceback|Error:|Killed|OutOfMemory" ~/lq/logs/distill_shard[0-3].log 2>/dev/null | tail -1 | cut -c1-200); echo "$st|$l"'
for h in local 10.20.0.12 192.168.1.234 dgx5cx7; do
  if [ "$h" = local ]; then r=$(bash -c "$q"); else r=$(ssh -o ConnectTimeout=8 "$h" "$q" 2>/dev/null) || r="連線失敗|"; fi
  echo "$h|$r"
done
