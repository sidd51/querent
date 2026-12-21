#!/usr/bin/env bash
# Download BIRD Mini-Dev (CC BY-SA 4.0). The data is never committed to this repo; run this instead.
set -euo pipefail
cd "$(dirname "$0")/data"

# 1) Questions + gold SQL + BIRD's fixed baseline prompt (2026 update, from Hugging Face).
HF=https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/main
for f in data/mini_dev_sqlite.jsonl baseline_inference/mini_dev_sqlite.jsonl; do
  mkdir -p "bird/$(dirname "$f")"
  curl -sL "$HF/$f" -o "bird/$f"
done

# 2) The 11 SQLite databases (about 800 MB zip).
[ -f minidev.zip ] || curl -L -o minidev.zip https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip
unzip -q -o minidev.zip 'minidev/MINIDEV/dev_databases/*' -d tmp_unzip
rm -rf dev_databases && mv tmp_unzip/minidev/MINIDEV/dev_databases . && rm -rf tmp_unzip
echo "done: $(ls dev_databases | wc -l) databases"
