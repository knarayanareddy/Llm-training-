#!/usr/bin/env bash
# Mac MLX-LM SFT starter. REF: Ch.05 §5.2. Run inside your mlx venv, plugged in, browsers closed.
set -euo pipefail
MODEL="${MODEL:-mlx-community/Qwen2.5-7B-Instruct-4bit}"
DATA="${DATA:-./data}"            # must contain train.jsonl + valid.jsonl (chat format)
OUT="${OUT:-./adapters/run1}"
ITERS="${ITERS:-500}"
BS="${BS:-4}"
LAYERS="${LAYERS:-16}"
LR="${LR:-1e-5}"
RANK="${RANK:-8}"

echo "== validate data =="
python - <<'EOF'
import json, os
for split in ("train.jsonl", "valid.jsonl"):
    p = os.path.join(os.environ.get("DATA", "./data"), split)
    n = 0
    for i, line in enumerate(open(p)):
        o = json.loads(line); ms = o["messages"]
        assert ms[0]["role"] == "user" and ms[-1]["role"] == "assistant", (split, i)
        assert len(ms[-1]["content"].strip()) > 0, (split, i)
        n += 1
    print(split, "OK", n)
EOF

echo "== train =="
python -m mlx_lm.lora \
  --model "$MODEL" \
  --data "$DATA" \
  --train \
  --fine-tune-type lora \
  --batch-size "$BS" \
  --num-layers "$LAYERS" \
  --iters "$ITERS" \
  --learning-rate "$LR" \
  --rank "$RANK" \
  --mask-prompt \
  --adapter-path "$OUT" \
  2>&1 | tee "$OUT.train.log"
# OOM? Apply ladder in order (Ch.05 §5.2.2): BS 2→1, LAYERS 8→4, add --grad-checkpoint, close apps.

echo "== verify adapter non-empty (checksums, not allclose — Ch.08 #5) =="
ls -la "$OUT" && md5 adapters.safetensors 2>/dev/null || md5sum "$OUT"/adapters.safetensors

echo "== smoke generate (3 samples) =="
python -m mlx_lm.generate --model "$MODEL" --adapter-path "$OUT" --max-tokens 200 \
  --prompt "Smoke test 1: introduce yourself briefly."
echo "DONE. Next: frozen-eval base-vs-adapter (Ch.04 Step 7), then fuse→GGUF (Ch.05 §5.2.4)."
