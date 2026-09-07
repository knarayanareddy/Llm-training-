# Chapter 02 — Methods That Work *For Sure*: Battle-Tested Stacks per Regime
> **RQs:** RQ3 (battle-tested methods). **Bar (§00/CoT-2):** ≥2 independent reproductions + runnable recipe + quantified resources + maintained 2025–26. Everything below passes. Anything that doesn't is quarantined in §2.7.

---

## 2.0 The master map (read this, then jump to your regime)

| Regime | Platform | "Works for sure" stack | Why this one | Recipe |
|--------|----------|------------------------|--------------|--------|
| R3 SFT | **Mac** | **MLX-LM LoRA/QLoRA** (`mlx_lm.lora`) | Native, maintained *today* (6.9k★, commit 2026-09-07), 4k+ ready models | §2.1 |
| R3 SFT | **Mac, alt** | **mlx-optiq** (`optiq lora train --method sft`) | Sensitivity-aware rank, fused-CE long-ctx, NEFTune | §2.1.5 |
| R3 SFT | **Modal 1-GPU** | **Unsloth + TRL** (QLoRA) | 2–5× faster single-GPU, ~5GB for 7B QLoRA, 500+ models | §2.2 |
| R3 SFT | **Modal multi-GPU / prod** | **Axolotl YAML** (FSDP2/DeepSpeed) | Declarative, diffable, deepest parallelism matrix, CI-able | §2.3 |
| R3 SFT | **Modal PyTorch-native** | **TorchTune** (+ Modal's DoppelBot template) | Modal's own blessed path; PyTorch-idiomatic recipes | §2.4 |
| R3 SFT | **Zero-code/GUI start** | **LLaMA-Factory** (optionally Unsloth backend) | Broadest model coverage, fastest first run | §2.4.3 |
| R4 align | **Either→Modal** | **SFT → DPO** (TRL/Axolotl/Unsloth; mlx-optiq on Mac) | DPO = 2026 default; 2 models in mem; 1 knob (β) | §2.5 |
| R4 align | special cases | **ORPO** (1 model, no ref), **KTO** (binary feedback), **GRPO** (verifiable rewards) | Data-format-driven choice (flowchart §2.5.1) | §2.5 |
| R2 DAPT | **Modal** | **Axolotl continued-pretrain** (packing + replay mix, FSDP/DeepSpeed) | Only framework with the full long-ctx + distributed recipe | §2.6.1 |
| R1 scratch ≤1B | **Modal/Mac-learn** | **nanoGPT-style PyTorch** (Karpathy lineage) / Modal hp-sweep template | $1–50, 15-min hello-trains, full control | §2.6.2 |
| Export/serve | Mac | **fuse → GGUF (Q4_K_M) → Ollama/LM Studio** | 3-source convergent chain | §2.1.6 |
| Export/serve | Modal | **merge → vLLM (+LoRA-swap) / GGUF** | DoppelBot pattern; Unsloth GGUF saver | §2.2.5 |

### Framework comparison — the settled ranking (5 sources convergent; Grade A ranking / B exact numbers)

| Framework | Single-GPU speed | VRAM (7B QLoRA) | Multi-GPU | Model coverage | Learning curve | Breaks when… |
|-----------|-----------------|-----------------|-----------|----------------|----------------|--------------|
| **Unsloth** | **2–5× (fastest)** | **~5 GB (lowest)** | OSS: **single only** (Pro = multi) | 500+ (Llama4/Qwen3.6/Gemma4/DeepSeekV4/gpt-oss…) | Low (notebooks) | You need TP/CP/EP, or your model lacks kernels |
| **Axolotl** | 1× baseline (5.8h vs 3.2h Llama-8B/A100-40GB) | ~12–20 GB | **Full: FSDP1/2, DeepSpeed, TP/CP/EP, multi-node** | 100+ (+multimodal, MoE) | Medium (YAML) | Learning curve; divisibility constraints (GPUs × seqlen × heads) |
| **TRL+PEFT** | Baseline (the reference) | ~14 GB (3B-LoRA datapoint; 7B higher) | Via Accelerate (you wire it) | All HF | Medium-high | You wanted tuned defaults — TRL gives primitives |
| **TorchTune** | ~1.2× w/ compile | ~7.4 GB | FSDP2 native | Meta-centric (Llama + friends) | Medium | Non-Meta models; single-GPU has no edge over Unsloth |
| **LLaMA-Factory** | 1–2× (Unsloth backend) | ~16 GB | DeepSpeed (≤1 node strong) | **100+ (broadest + GUI)** | **Lowest** | Production repro; above-1-node; UI boundary |
| **MLX-LM** (Mac) | N/A (Mac-only; 2–4× slower than CUDA) | §1.2.2 (unified RAM) | **No** | 4,255+ mlx-community | Low (CLI) | Multi-day runs; anything needing CUDA/NCCL |

**Cost corollary:** on Modal A100-40GB ($2.10/hr), the 3.2h-vs-5.8h gap = **$6.70 vs $12.20 per 8B-QLoRA run**. Framework choice is budget choice. (Grade B — benchmark without full methodology; direction robust.)

---

## 2.1 R3-on-Mac: MLX-LM LoRA/QLoRA (the Mac "works for sure")

**Why it passes the bar:** official Apple-adjacent framework, 6.9k★, commits within hours of this writing, 4+ independent guides with convergent flags, quantified footprints (§1.2.2), built-in LoRA/QLoRA/DoRA + convert + fuse + server. (Grade A.)

### 2.1.1 Install + data layout

```bash
pip install mlx-lm  # Apple Silicon only; needs macOS + Python 3.10+
mkdir -p ./my-data && ls ./my-data
# REQUIRED layout: ./my-data/train.jsonl  ./my-data/valid.jsonl  (names matter)
# Format A (chat, recommended): {"messages": [{"role":"user","content":"..."}, {"role":"assistant","content":"..."}]}
# Format B (completion):        {"prompt": "...", "completion": "..."}
```

**Data rules (from 3+ guides, Grade A):** JSONL, one object/line; keep total length ~512–1,024 tokens/ex during training unless you've planned long-ctx (§2.1.4); **mask the prompt** (loss on assistant only) for chat data; dedup + decontaminate vs your eval (Ch.03/Ch.07).

### 2.1.2 The canonical LoRA command (annotated)

```bash
python -m mlx_lm.lora \
  --model mlx-community/Ministral-8B-Instruct-2410-4bit \
  --data ./my-data \
  --train \
  --fine-tune-type lora \
  --batch-size 4 \
  --num-layers 16 \
  --iters 1000 \
  --learning-rate 1e-5 \
  --rank 8 \
  --adapter-path ./adapters \
  --mask-prompt \
  --grad-checkpoint   # add when memory-tight (trades speed for memory)
```

**Flag bible (convergent across insiderllm + saketkmr + gitconnected guides; Grade A for existence, B for defaults):**

| Flag | Default | What it does | When to touch it |
|------|---------|--------------|------------------|
| `--iters` | 1000 | Training iterations (NOT epochs) | **300–600 usually enough for 200–500 examples.** Scale iters ≈ epochs × (N/bs). More data → more iters, not blindly 1000. |
| `--batch-size` | 4 | Micro-batch | **First OOM lever: 4→2→1.** Smaller = slower, less stable; compensate with more iters. |
| `--num-layers` | 16 | How many (last) layers get LoRA | **Second OOM lever: 16→8→4.** Fewer = less capacity + less memory. Full coverage (all layers) = max quality if RAM allows. |
| `--learning-rate` | 1e-5 | Step size | Mac-LoRA default that works. If loss flat → try 3e-5/5e-5 cautiously; if spiky/diverging → 5e-6. (CUDA-Unsloth doctrine says 2e-4 — **different stack, different scale; don't cross-apply blindly.**) |
| `--rank` | 8 | LoRA rank | 4 (tight) / 8 (default) / 16 (quality). Higher = more capacity + memory + overfit risk on small data. |
| `--fine-tune-type` | lora | `lora` / `dora` / `full` | **lora** default. `dora` when a measured LoRA baseline leaves a quality gap (ICML'24: ≥LoRA at same rank, no infer overhead). `full` only ≤3B on big Macs. |
| `--mask-prompt` | off | Loss on assistant tokens only | **ON for chat/instruction data.** Off = model learns to predict prompts too (usually wrong). |
| `--grad-checkpoint` | off | Recompute activations | **ON when OOM.** ~20–30% slower, big memory win. |
| `--resume-adapter-file` | — | Continue from adapters.npz | Two-stage flows (general→specific domain). |
| `--adapter-path` | — | Where adapters.safetensors + config land | Version this directory (git-lfs/dvc or timestamped). |

### 2.1.3 QLoRA on Mac = quantize first, then train (automatic)

```bash
# One-time: 4-bit base (or just download an mlx-community *-4bit model — preferred)
python -m mlx_lm.convert --hf-path meta-llama/Llama-3.1-8B-Instruct -q --q-bits 4 --mlx-path ./mlx-llama-8b-4bit

# Train against the QUANTIZED model → QLoRA is automatic
python -m mlx_lm.lora --model ./mlx-llama-8b-4bit --train --data ./my-data --iters 500 --mask-prompt
```

**Memory-saving ladder (in order — Grade A, 3 sources):** batch-size ↓ → num-layers ↓ → grad-checkpoint ON → close apps (browser = 4–8GB!) → smaller model / fewer iters. Don't skip to "smaller model" before trying 1–4.

### 2.1.4 Long context on Mac (>4k)

- Default MLX CE materializes big logits; for 8k+ use **mlx-optiq** (`--fused-dpo` for DPO; fused cut-CE for SFT; OPTIQ_FLASH_ATTN tiled backward) — documented to hold 8k+ on 24GB (Grade B).
- Cap KV-cache, keep peak <75% RAM, expect linear prefill growth; MLX is stable 4–32k, MLC-LLM better 64–128k (inference).

### 2.1.5 Alternative: mlx-optiq (SFT + DPO, sensitivity-aware)

```bash
pip install mlx-optiq  # check repo for current install
# SFT
optiq lora train mlx-community/Qwen3.5-4B-OptiQ-4bit --method sft --data ./my_data --iters 200 -o ./my_sft_adapter
# DPO on top (standard two-stage): mount SFT adapter, KL beta 0.1, LR defaults 5e-5
optiq lora train mlx-community/Qwen3.5-4B-OptiQ-4bit --method dpo --data ./my_pref_data \
  --mount-adapter ./my_sft_adapter --dpo-beta 0.1 --fused-dpo --iters 200 -o ./my_dpo_adapter
# Use
# mlx_lm.load(base, adapter_path='./my_adapter')
```

Extras: `--neftune-noise-alpha 5..15` (SFT-only noisy embeddings; off default, mirrors TRL); `optiq lora info` per-layer rank inspection. (Grade B — single-vendor docs, specific + falsifiable.)

### 2.1.6 Test + fuse + export (the-portable-chain, Grade A — 3 sources)

```bash
# 1. Test with adapter (BEFORE fusing — adapters are swappable, fuses aren't)
python -m mlx_lm.generate --model <base-4bit> --adapter-path ./adapters --max-tokens 400 \
  --prompt "Your templated test prompt"

# 2. Fuse adapter into base → standalone HF-style model
python -m mlx_lm.fuse --model <base> --adapter-path ./adapters --save-path ./fused-model [--de-quantize]

# 3a. GGUF via llama.cpp (portable: Ollama/LM Studio/llama-server)
python llama.cpp/convert_hf_to_gguf.py ./fused-model --outfile ./model-f16.gguf
# (older convert.py path: python convert.py --vocab-type hfft ./fused-model  ← the vocab-type gotcha)
llama-quantize ./model-f16.gguf ./model-Q4_K_M.gguf Q4_K_M

# 3b. OR let Ollama convert:  printf 'FROM ./fused\nPARAMETER temperature 0\n' > Modelfile && ollama create my-model -f Modelfile
ollama run my-model "smoke test prompt"
```

**Validate post-fuse/post-quant (Grade A wisdom):** merged weights can drift format adherence ("merge shock"); Q4_K_M keeps ~97% MMLU in cited bench (Grade B) — but **your** task metric is the judge. Re-run your 100-ex eval after EVERY artifact change (adapter → fused → GGUF → quant).

---

## 2.2 R3-on-Modal-1-GPU: Unsloth + TRL (the speed "works for sure")

**Why it passes:** NVIDIA-guide-validated, 500+ models, HF-writeup "0% accuracy degradation vs QLoRA" (hand-written Triton, no approximation), own hyperparameter doctrine (fetched primary), GRPO/DPO/RLHF suite, GGUF export. Limit: **OSS = single-GPU** (multi-GPU = Pro $10/mo per 2026 reports — verify live). (Grade A.)

### 2.2.1 The canonical Unsloth QLoRA script (annotated minimal)

```python
from unsloth import FastModel
import torch
from trl import SFTTrainer
from transformers import TrainingArguments

model, tokenizer = FastModel.from_pretrained(
    "unsloth/Qwen3-30B-A3B",   # or unsloth/phi-4-bnb-4bit, unsloth/llama-3.1-8b..., etc.
    max_seq_length = 2048,
    load_in_4bit = True,        # QLoRA
    # load_in_8bit = False,     # more accurate, 2x memory
    # full_finetuning = False,
)
# --- LoRA config (Unsloth doctrine, Grade A-primary) ---
# r=16 (start; 8 fast / 32-128 complex), alpha=r or 2r, dropout=0 (0.05-0.1 if overfit),
# target ALL linear: q,k,v,o,gate,up,down; bias none; grad-ckpt "unsloth"; seed 3407; rsLoRA optional
# (see Ch.04 for the full hyperparameter table + when to deviate)
```

Training args starter (spheron 2026 pattern, corroborated by Unsloth docs — Grade B):
`per_device_bs=2–4` (fit-dependent), `grad_accum` → eff-bs ~16, `epochs 1–3`, `lr 2e-4`, `warmup 5–10%`, `cosine/linear`, `paged_adamw_8bit`, `wd 0.01`, `max_grad_norm 0.3`, `seed 3407`, `bf16`, `grad-ckpt "unsloth"`, `packing False` (True only with boundary masking — Ch.08 #3), `train_on_responses_only` with YOUR template's instruction/response parts (Ch.08 #1–2).

### 2.2.2 The multi-stage combo (Grade B — theaiengineer 08-2026, fresh + sensible)
**Unsloth for SFT → Axolotl for DPO/alignment.** Rationale: SFT is compute-bound (Unsloth kernels win); DPO needs policy+ref in memory (2× VRAM — Axolotl multi-GPU distribution pays off). LLaMA-Factory + Unsloth backend ≈ native Unsloth speed (−6%) with GUI + broadest coverage — a legitimate third combo.

### 2.2.3 Unsloth OOM ladder (single GPU)
micro-bs ↓ (→1) → grad-accum ↑ (hold eff-bs) → grad-ckpt "unsloth" → seq-len ↓ → rank ↓ (32→16→8) → 4-bit (already?) → smaller base. 70B QLoRA fits <48GB (Unsloth claim, Grade B — verify on your GPU).

### 2.2.4 Unsloth GRPO / reasoning (Grade B — Unsloth+Qwen3 docs)
Advanced GRPO-LoRA notebooks (Qwen3-4B): proximity rewards, Open-R1 math, vLLM eval, custom templates beyond "think"; **pre-finetune formatting first** (else GRPO burns budget on format); **75%-reasoning/25%-general mix** (NVIDIA-math + FineTome) preserves base reasoning. RL-LR ≈ 5e-6, NOT 2e-4.

### 2.2.5 Unsloth export (Grade A-pattern — AMD-GPU guide 01-2025 + Unsloth docs)
```python
from unsloth.save import unsloth_save_pretrained_gguf
unsloth_save_pretrained_gguf(trainer.model, "ggufmodel", tokenizer, quantization_method="q4_k_m")
# + merged-16bit save for HF/vLLM. Re-eval every artifact (Ch.07) — merge/quant shock is real.
```

## 2.3 R3-on-Modal-multi-GPU/prod: Axolotl YAML (the reproducibility "works for sure")

**Why it passes:** deepest parallelism matrix (FSDP1/2, DeepSpeed, TP/CP/EP composable via DeviceMesh, torchrun/Ray multi-node), YAML-diffs-in-PRs, CI-able, releases through v0.18 (FP8-torchao, async-GRPO+vLLM, TiledMLP/ALST, ND-parallelism), 100+ models + multimodal + MoE. Slower than Unsloth 1-GPU (5.8h vs 3.2h bench) — the price of generality. (Grade A.)
**Recipe:** `configs/axolotl-llama-8b-qlora.yaml` (this repo) + `accelerate launch --multi_gpu ... -m axolotl.cli.train config.yml` (Ch.06 §6.3). Start: LoRA r16 α16 all-linear, packing OFF (masked-only), lr 2e-4, 1–3 epochs, bf16, grad-ckpt, seed 42, W&B. Multi-GPU: pick ONE of FSDP2 / DeepSpeed (check current Axolotl guidance — older notes preferred DeepSpeed for stability; FSDP2 + CPU-swap now prominent), verify divisibility (GPUs × seqlen × heads), preprocess-once on 1 GPU. Long-ctx: SP degree / ALST (context ~linear, throughput efficiency collapses — 0.88× @SP8/4090s in cited bench — budget accordingly).

## 2.4 TorchTune + LLaMA-Factory + TRL (the other "works for sure" legs)

### 2.4.1 TorchTune — PyTorch-native, Modal-blessed (Grade A-primary)
Modal's own DoppelBot fine-tunes with torchtune. Recipes: LoRA / QLoRA / full-FT / DPO for Llama-class; FSDP2 native; checkpoints = merged weights + separate small LoRA weights; generation + post-train quantization recipes included.
```bash
tune ls                                                        # recipes+configs for YOUR version
tune run lora_finetune_single_device --config llama3/8B_lora_single_device      # peak ~18.5GB (24GB GPU OK)
tune run lora_finetune_single_device --config llama3/8B_qlora_single_device     # peak <10GB
tune run --nproc_per_node 2 lora_finetune_distributed --config llama3/8B_lora   # multi-GPU
```
Choose when: PyTorch team, Llama-family focus, or building on Modal's template. No single-GPU edge over Unsloth.

### 2.4.2 TRL + PEFT — the control layer (Grade A)
TRL is what Axolotl calls and Unsloth integrates: SFTTrainer/DPOTrainer (+IPO/KTO/ORPO/GRPO), packing, padding-free batching, Liger-Kernel, vLLM-sleep GRPO, Ring Attention, ALST/Ulysses splitting. Choose when building custom loops / novel post-training / research. You supply Accelerate config + memory plan + parallelism — primitives, not defaults.

### 2.4.3 LLaMA-Factory — zero-code start, broadest coverage (Grade B+)
100+ model templates (tokenizer quirks + chat formatting handled), LlamaBoard WebUI + CLI, methods SFT/RLHF/DPO/KTO/ORPO/CPT (+unique DoRA/LoRA+/PiSSA), Day-0 support for Qwen3/Gemma-3-class, Unsloth backend (−6% vs native), FA2/Liger/vLLM integrations, DeepSpeed ≤1-node. 2026 convergence note: Unsloth/Axolotl/LF now ALL cover LoRA/QLoRA/full/GRPO/DPO/vision — old gaps closed (theaiengineer 08-2026). Choose when: unsure where to start, widest model coverage, non-engineer operators. Graduate to Axolotl YAML/CLI for production repro.

## 2.5 R4 alignment stacks (detail in Ch.07 — the short map)

| Case | Stack | Recipe pointer |
|------|-------|---------------|
| Default (pairs) | SFT-adapter → **DPO** (TRL/Axolotl/Unsloth; mlx-optiq on Mac) | β sweep DOWN 0.1→0.01, LR 5e-6, 1 epoch, margin must widen |
| No anchor / tiny VRAM | **ORPO** (1 model, joint loss) | Compare vs SFT→DPO on YOUR eval |
| Binary feedback | **KTO** (incl. paired — HF sweep: often ≥DPO) | Production-thumbs pipeline |
| Verifiable rewards | **GRPO** (Modal + vLLM + TRL/open-r1/Unsloth/Axolotl-async) | Pre-format SFT first; 75/25 mix |
| Frontier max | PPO + trained RM (4 models, multi-node) | Lab territory; DPO first anyway |

## 2.6 R2 + R1 paths (full methodology in Ch.04/Ch.06)

### 2.6.1 R2 continued pretraining — Axolotl CPT + replay (Grade A/B)
Recipe: base model + domain corpus + **5–30% general replay** (10–30% per Elhady/Zheng/Guo-2024/25 — "essentially eliminates forgetting"; ADEPT/ICLR-2026 selective-expansion is the frontier alternative), packing + FSDP/DeepSpeed, LR ~1e-5–1e-4 (below SFT), cosine, Domain-weight by pool size (≤10–30% if ≤100M tokens — 2026 scaling paper), repetition ≤4×, capability spot-checks EVERY eval. Modal multi-GPU; Mac only for toy-scale ablations.

### 2.6.2 R1 from scratch ≤1B — nanoGPT-style / Modal template (Grade A-pattern)
Karpathy-lineage PyTorch Transformer (GPTConfig: block/vocab/layers/heads/embed) on TinyStories (87MB-class model, "Once upon a time" generations) or Shakespeare-char; Modal hp_sweep_gpt template (A10G, ~15 min, <$1, grid-search + early stopping + TensorBoard + checkpointing). Train YOUR BPE (tiktoken/HF-tokenizers, 32–128k) on representative text. Chinchilla-tokens (20×), proxy-ablated mixes, MFU 30–60%. This is the learn-everything path — and the only sane R1 on these platforms.

## 2.7 Quarantine: promising / experimental / NOT "works for sure" (yet)

| Item | Status | Why quarantined |
|------|--------|----------------|
| Full-FT 13B+ on 1 GPU | Possible w/ FSDP-CPU-offload, slow | Works, but LoRA matches 90%+ of gains — justify the 10–50× cost first |
| MLX Thunderbolt multi-Mac RDMA | v0.30.1+ experimental | Single-vendor claim, no independent repro found — verify, don't plan on it |
| Soup layer-streaming (8B on 4GB laptop GPU) | Falsifiable, unverified here | Fresh repo (09-2026); test locally before depending |
| 7–12× MoE speedups, 70%-less-VRAM absolutes | Marketing ranges | Direction true, numbers setup-dependent — YOUR benchmark decides (H) |
| R1 7B+ on Modal-as-side-project | Technically possible | Chinchilla math: $10k+ — a budget decision, not a method |
| MPS-based training recipes | Works for toys | ~4GB cap / OOM ~2k tokens — porting fallback, not a training platform |

## 2.8 Chapter 02 checklist

- [ ] Stack chosen from §2.0 map (one-liner why); limits acknowledged (Unsloth-1-GPU / Axolotl-curve / MLX-no-distributed).
- [ ] Recipe source pinned (version + config file committed); smoke passed before full run.
- [ ] OOM ladder + LR doctrine for YOUR stack on hand (Ch.04); export path chosen BEFORE training.
- [ ] Nothing from §2.7 on the critical path without a fallback.

*Next: Chapter 03 — datasets & curation (the longest chapter, deservedly).*