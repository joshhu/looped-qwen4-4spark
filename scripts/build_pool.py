#!/usr/bin/env python3
"""只建題庫：呼叫原作者 distill_v3_direct.load_unit_tested_pool（KodCode + LeetCodeDataset + MBPP），
並用 BenchmarkDedup 排除評測題。不呼叫本機模型、不上傳 HF。"""
import argparse, json, sys
from pathlib import Path

ROOT = Path("/workspace/loopedqwen")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from distill_v3_direct import BenchmarkDedup, load_unit_tested_pool

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "data/v3_bugopt/rlvr_pool.jsonl"))
ap.add_argument("--cache-dir", default="/workspace/cache/pool")
ap.add_argument("--max-pool", type=int, default=2400)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
Path(a.cache_dir).mkdir(parents=True, exist_ok=True)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
pool = load_unit_tested_pool(Path(a.cache_dir), BenchmarkDedup(ROOT), max_pool=a.max_pool, seed=a.seed)
with open(a.out, "w") as f:
    for p in pool:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")
by = {}
for p in pool:
    by[p["harness"]] = by.get(p["harness"], 0) + 1
print(f"[build_pool] 寫入 {len(pool)} 題 -> {a.out} {by}", flush=True)
