# Chapter 05 — Apple Silicon Playbook: Train on Your Mac, End to End
> **Scope:** M1/M2/M3/M4 (Air/Pro/Max/Ultra/Studio). **Doctrine: MLX-first.** MPS only for porting; llama.cpp/Ollama for serving. All memory numbers assume the **0.75× derate** (Ch.01).

---

## 5.0 Which Mac does what (buy/plan against this)

| Your Mac | Unified RAM | GPU-usable (~75%) | Do this | Don't attempt |
|----------|-------------|-------------------|---------|---------------|
| Air/Pro 8GB | 8 | ~6 | 3B LoRA; 7B QLoRA smoke (tight, close everything) | 7B full-LoRA, 14B |
| Air/Pro 16GB | 16 | ~12 | **7–8B QLoRA** (the MacBook sweet spot, ~6–8GB working) | 14B full, 30B |
| Pro/Max 32–36GB | 32–36 | ~24–27 | 7B full-LoRA (~14GB), **14B QLoRA** (~9GB), 14B LoRA (tight) | 30B full, 70B |
| Max 48–64GB | 48–64 | ~36–48 | **30B QLoRA** (~17GB), 14B full-LoRA, 32B QLoRA | 70B full, 70B QLoRA (tight-borderline) |
| Max/Ultra 96–128GB | 96–128 | ~72–96 | **70B QLoRA** (tight-but-works), 30B full-ish | 70B full-FT, multi-day 70B runs (use Modal) |
| Ultra 192GB+ | 192+ | ~144+ | 70B bf16 SFT experiments, 405B-Q2 inference | R1 7B pretraining (still too slow — physics) |

**Throughput planning (Grade B):** 7B QLoRA ≈ 250–400 tok/s train; Mistral-7B/5k-ex ≈ 90 min on M2 Max 32GB. Scale linearly for first estimates, then measure yours (§1.2.4 Monday rule).

---

## 5.1 Setup (30 minutes, once)

```bash
# 0. macOS + Xcode CLT + Homebrew Python 3.10/3.11 (Apple Silicon native — `uname -m` => arm64)
python3 --version  # 3.10+

# 1. venv (never system pip)
python3 -m venv ~/.venvs/mlx && source ~/.venvs/mlx/bin/activate
pip install -U pip wheel

# 2. MLX stack
pip install mlx-lm  # pulls mlx; adds mlx_lm.{lora,convert,fuse,generate,server}
# Optional: mlx-optiq (SFT+DPO CLI), mlx-vlm (multimodal), llama.cpp + ollama (serve)
pip install mlx-optiq  # if available for your Python; else follow repo install
brew install ollama    # serve path; llama.cpp via brew or source for convert/quantize

# 3. Verify (the 60-second smoke)
python -m mlx_lm.generate --model mlx-community/Llama-3.2-3B-Instruct-4bit \
  --prompt "Say OK" --max-tokens 8
# Expect: OK-ish output, no traceback. If download stalls, check HF connectivity/proxy.
```

**Environment hygiene (Grade A wisdom):** one venv per project; `pip freeze > requirements.txt` committed; models cached under `~/.cache/huggingface` (watch disk — 70B pulls are 40GB+); never train on battery (thermal throttle lies to your benchmarks — plug in, ventilate).

---

## 5.2 The canonical Mac SFT run (copy-paste, then adapt)

### 5.2.1 Data (15–60 min)

```bash
mkdir -p project/{data,adapters,eval} && cd project
# data/train.jsonl + data/valid.jsonl — chat format, template-canonical, deduped, decontaminated (Ch.03/04)
head -n 2 data/train.jsonl
python - <<'EOF'
import json
# validate: every line parses, roles alternate user/assistant, assistant non-empty, lengths sane
for i, line in enumerate(open('data/train.jsonl')):
    o = json.loads(line); ms = o['messages']
    assert ms[0]['role'] == 'user' and ms[-1]['role'] == 'assistant', i
    assert len(ms[-1]['content'].strip()) > 0, i
print('train.jsonl OK')
EOF
```

### 5.2.2 Train (the command + the ladder)

```bash
source ~/.venvs/mlx/bin/activate
# Baseline first (Ch.04 Step 1): generate from BASE on 5 eval prompts, save outputs to eval/base_v1/
# Then:
python -m mlx_lm.lora \
  --model mlx-community/Qwen2.5-7B-Instruct-4bit \
  --data ./data \
  --train \
  --fine-tune-type lora \
  --batch-size 4 \
  --num-layers 16 \
  --iters 500 \
  --learning-rate 1e-5 \
  --rank 8 \
  --mask-prompt \
  --adapter-path ./adapters/run1
```

**During training, watch (Ch.04 §4.3):** loss ↓ smooth; peak mem <75% total (Activity Monitor / `sudo powermetrics`); time/iter stable (slowdown = swap/throttle — stop, cool, reduce). Save terminal log: `... 2>&1 | tee adapters/run1/train.log`.

**OOM ladder (apply in order — Grade A):**
1. `--batch-size 2` → `1`
2. `--num-layers 8` → `4`
3. Add `--grad-checkpoint`
4. Quit browsers/slack/zoom (reclaim 4–8GB), unplug external 4K (compositor tax is real)
5. `--iters` down + `--rank 4` / smaller base (7B→3B) / shorter max tokens
6. Still OOM → your model-tier exceeds your Mac (§5.0) — move to Modal Ch.06 (no shame; physics).

### 5.2.3 Evaluate (same day — never "tomorrow")

```bash
python -m mlx_lm.generate --model mlx-community/Qwen2.5-7B-Instruct-4bit \
  --adapter-path ./adapters/run1 --max-tokens 400 --prompt "$(cat eval/prompt_001.txt)"
# Score ALL frozen eval prompts base-vs-adapter (script it — eval/run_eval.sh), record deltas in eval/scores_run1.md
```

### 5.2.4 Fuse + quantize + serve (only after eval passes)

```bash
python -m mlx_lm.fuse --model mlx-community/Qwen2.5-7B-Instruct-4bit \
  --adapter-path ./adapters/run1 --save-path ./fused/run1
# Re-eval fused/ (merge-shock check) — must match adapter scores within noise.
python /path/to/llama.cpp/convert_hf_to_gguf.py ./fused/run1 --outfile ./gguf/run1-f16.gguf
llama-quantize ./gguf/run1-f16.gguf ./gguf/run1-Q4_K_M.gguf Q4_K_M
# Re-eval Q4_K_M (quant-drift check), then:
printf 'FROM ./gguf/run1-Q4_K_M.gguf\nPARAMETER temperature 0\n' > Modelfile && ollama create my-model-run1 -f Modelfile
ollama run my-model-run1 "final smoke test"
```

**Serve alternatives:** `python -m mlx_lm.server` (OpenAI-compatible, MLX-native — best for MLX artifacts); `llama-server` (GGUF, portable); Ollama (easiest UX). For apps: MLX Swift (research-grade iteration) vs Core ML/Neural Engine (locked production) — Ch.01 §1.2.3.

---

## 5.3 DPO on Mac (mlx-optiq two-stage — Grade B)

```bash
optiq lora train mlx-community/Qwen3.5-4B-OptiQ-4bit --method sft --data ./data_sft --iters 200 -o ./adapters/sft
optiq lora train mlx-community/Qwen3.5-4B-OptiQ-4bit --method dpo --data ./data_pref \
  --mount-adapter ./adapters/sft --dpo-beta 0.1 --fused-dpo --iters 200 -o ./adapters/dpo
optiq lora info ./adapters/dpo  # inspect per-layer ranks
```
Use `--fused-dpo` beyond ~4k context; NEFTune (`--neftune-noise-alpha 5..15`) SFT-only; keep the SFT adapter (it's your rollback + your ref).

---

## 5.4 Long-context on Mac (4k → 32k — Grade B)

- 4–8k: default MLX + grad-ckpt + small batch; optiq fused-CE helps SFT.
- 8k+: optiq `--fused-dpo`/tiled-flash-attn; cap KV-cache; expect linear prefill growth; MLX stable to ~32k.
- 64–128k: **inference-only story** (MLC-LLM paged-KV); don't plan Mac *training* here.
- Data: long examples must be REAL long tasks (summarization, repo-QA), not concatenated shorts (that teaches nothing).

---

## 5.5 Mac dos and don'ts (the short list — full taxonomy in Ch.08)

**Do:** MLX-first; 4-bit bases from mlx-community; mask-prompt; template-canonical data; batch→layers→grad-ckpt ladder; close apps; plug in + ventilate; eval-frozen-before-train; checksum-verify adapters; re-eval every artifact hop; keep peak <75% RAM.
**Don't:** MPS-for-training; full-FT >3B; transplant CUDA LRs (2e-4) to MLX; train on battery; skip valid.jsonl; fuse before eval passes; assume GGUF == fused (re-eval!); attempt multi-GPU/R1-7B (physics says no).

---

## 5.6 When to leave the Mac (no-shame off-ramps → Ch.06)

- Model×method exceeds 0.75×RAM after the ladder → Modal A10/A100.
- Wall-clock > overnight for one run → Modal H100 (2–4× faster + sweeps in parallel).
- Need multi-GPU/FSDP/long-ctx-SP/vLLM/GRPO/distributed → Modal (+Axolotl).
- 70B QLoRA on <96GB Mac → Modal H100 (~$4/hr, hours not days).

*Next: Chapter 06 — the Modal playbook (GPUs, Volumes, Axolotl/Unsloth, sweeps, cost control).*
