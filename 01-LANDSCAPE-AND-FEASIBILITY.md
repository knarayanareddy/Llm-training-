# Chapter 01 — Landscape & Feasibility: What Each Platform Can Actually Do
> **RQs covered:** RQ1 (platform envelopes), RQ2 (regime→platform mapping). **Read this first** — it prevents 90% of impossible training plans.

---

## 1.1 The four training regimes (R1–R4) — why this distinction runs the whole report

"Train an LLM" means four different engineering problems separated by roughly **1000× in compute/cost**. Every recommendation in Chapters 02–09 is keyed to these regimes:

| Regime | Name | What happens | Typical data scale | Typical compute | Who does it |
|--------|------|--------------|--------------------|-----------------|-------------|
| **R1** | Pretrain **from scratch** (random init → base model) | Full next-token training on trillions of tokens | 20+ tokens/param (Chinchilla); 100B–15T tokens in practice | 100s–100,000s of GPU-hours | Frontier labs; researchers at ≤1B scale |
| **R2** | **Continued / domain-adaptive pretraining (DAPT/CPT)** | Keep training an open base model on unlabeled domain text | 1M–10B tokens domain + replay mix | 1–100 GPU-hours (1–8B models) | Domain teams (medical, legal, code, finance) |
| **R3** | **Supervised fine-tuning (SFT / instruction tuning)** | Train on (prompt → ideal response) pairs, usually via LoRA/QLoRA | 500–1M examples (1k–100k typical) | Minutes–hours on 1 GPU / Mac | **Almost everyone — the sweet spot** |
| **R4** | **Preference alignment** (DPO/ORPO/KTO/GRPO/RLHF) | Optimize on (chosen vs rejected) or reward signals, after SFT | 10k–500k pairs (DPO comfort 50–100k) | ~1–3× SFT cost (DPO); more for online RL | Teams needing style/safety/reasoning control |

**The honest headline (Grade A — convergent across all sources):**
- On **Apple Silicon**: R3 is the sweet spot (LoRA/QLoRA to 30B+ on big Macs); R4-SFT→DPO works via MLX tools; R2 is possible at small scale with patience; **R1 beyond ~1B params is not realistic** (no multi-GPU, ~2–4× slower than CUDA per step, memory-bandwidth bound).
- On **Modal**: R3 trivially; R4 fully (DPO→GRPO, multi-GPU); R2 comfortably (1–8B, multi-GPU, DeepSpeed/FSDP); **R1 only at SLM scale** (10M–1B, e.g., nanoGPT-style on Shakespeare/TinyStories/FineWeb-Edu slices) unless you have a large budget — 7B Chinchilla-optimal pretraining is ~140B tokens ≈ thousands of H100-hours ≈ tens of thousands of dollars (math in §1.4).

### 1.1.1 The one-paragraph decision rule

> **If you want a model that behaves differently (format, tone, domain skill, tool use): do R3 SFT with LoRA/QLoRA** — on your Mac if the model fits in ~75% of your unified RAM (derate rule, §1.2), else on 1 Modal GPU. **If you then need preference/style/safety shaping: add R4 DPO** (pairs) or KTO (thumbs) or GRPO (verifiable rewards). **Only do R2** if the base model genuinely lacks your domain's *unlabeled* knowledge (rare jargon, private corpus) AND you have 100M+ domain tokens. **Only do R1** as a learning exercise (≤1B) or with lab-scale budget. Everything else is detail — and this report is the detail.

---

## 1.2 Apple Silicon envelope (Mac)

### 1.2.1 The architecture in one picture

Apple Silicon (M1/M2/M3/M4, Pro/Max/Ultra) is a **unified-memory SoC**: CPU, GPU, (Neural Engine) share one RAM pool with **zero-copy** access. There is **no VRAM wall** — the whole pool (minus OS + a GPU-usable derate) is addressable by the training framework. This is the opposite of NVIDIA, where a 24GB RTX 4090 hard-caps you at 24GB no matter how much system RAM you have.

**Consequences (all Grade A/B, multi-source):**
1. **Capacity beats speed.** A 32GB Mac fine-tunes models that OOM a 24GB RTX 3090. But per-step throughput is ~2–4× slower than CUDA when the model fits in VRAM (Grade B — exact factor varies by op/model; treat as range).
2. **The GPU-usable derate.** The GPU can use only ~75% of system RAM in practice (e.g., ~96GB of 128GB; sources: scalastic 08-2025, MLX community wisdom). **Always plan against 0.75× your RAM, and keep peak <75% of total to avoid memory-pressure collapse** (branch8 04-2026 rule of thumb). So a "32GB Mac" is really a "~24GB training box."
3. **No multi-GPU (for practical purposes).** MLX ≥0.30.1 documents experimental Thunderbolt RDMA multi-Mac (Grade C — verify at train time); llama.cpp has an RPC backend. Neither is a "works for sure" distributed-training story. Plan single-node.
4. **CUDA-only software doesn't exist here.** No FlashAttention (upstream), no bitsandbytes (no optimized MPS build), no TensorRT, no DeepSpeed/FSDP-over-NVLink. MLX is the native path; PyTorch-MPS is a porting fallback with caps (§1.2.3).
5. **Precision/quant:** MLX supports 3–8-bit + mxfp8/nvfp4-class quants; llama.cpp GGUF 2–8-bit. 4-bit QLoRA is the capacity enabler.

### 1.2.2 What fits where — the tier tables (convergent, Grade A for tiers / B for absolute GB)

**Inference ceilings (Q4-quantized, from codersera 05-2026 + buildmvpfast 03-2026, cross-checked):**

| Unified RAM | Realistic inference ceiling | Representative model | Rough speed (M4 Max, Q4) |
|-------------|-----------------------------|----------------------|--------------------------|
| 8 GB | 3–4B dense, small MoE | Gemma-class 2–3B, Phi-3.5-mini | 60–90 tok/s |
| 16 GB | 7–8B dense | Llama 3.x 8B, Mistral 7B, Qwen 2.5 7B | 50–70 tok/s |
| 24 GB | 13–14B dense | Qwen 2.5/3 14B | 30–45 tok/s |
| 32 GB | 30B MoE (the sweet spot) | Qwen3-Coder-30B-A3B-class | ~100+ tok/s (MoE sparse) |
| 48 GB | 30–40B dense | Command-R 35B-class | 18–25 tok/s |
| 64 GB | 70B Q4 comfortably | Llama 3.1 70B, big MoEs | 12–15 tok/s |
| 96–128 GB | 70B bf16, 8×22B MoE | Mixtral 8×22B, DeepSeek-class (agg. quant) | 8–15 tok/s (70B FP16) |
| 192 GB Ultra | 405B @Q2, DeepSeek-class @Q3 | Llama 3.1 405B Q2_K | 3–6 tok/s |
| 512 GB Studio-class | Frontier MoE @Q4 | DeepSeek-class Q4 | 15–25 tok/s |

**Fine-tuning footprints with MLX-LM (LoRA/QLoRA/DoRA — insiderllm 02-2026 + digitalapplied 06-2026 + buildmvpfast 03-2026, convergent):**

| Model | BF16 weights | 4-bit weights | Min unified RAM (fine-tune) | Comfortable Mac | Notes |
|-------|-------------|---------------|-----------------------------|-----------------|-------|
| 3B | ~6 GB | ~1.5 GB | ~4–6 GB | 8 GB Air | Easy; full-LoRA possible |
| 7–8B | ~14–16 GB | ~3.5–4 GB | ~8–9 GB working | 16 GB Mac | QLoRA ~6–8GB working; the MacBook sweet spot |
| 14B | ~28 GB | ~7 GB | ~14–18 GB | 32 GB Mac | Full LoRA ~14GB / QLoRA ~9GB (M3 Pro 36GB data point) |
| 30–32B | ~64 GB | ~16 GB | ~20–25 GB | 48–64 GB Mac | QLoRA ~17GB on M4 Max 64GB (data point) |
| 70B | ~140 GB | ~35 GB | ~42–48 GB | 64GB+ (96–128GB realistic) | Tight; QLoRA-only; small batches, few layers, grad-ckpt |

**Anchoring real-world data point (Grade B):** Mistral 7B QLoRA on 5,000 examples ≈ **90 minutes on M2 Max 32GB, peak ~7GB RAM** (codersera). Use this to sanity-check your own throughput: if your 7B/5k run takes 5× that, something is misconfigured (batch too small, no grad-ckpt accounting, thermal throttle, or swap).

**Memory math you can do on a napkin (Grade A — standard formulas):**
- Weights: `P params × bytes/param` → BF16/FP16 = 2 B/param; FP32 = 4; 4-bit ≈ 0.5 B/param (+ ~5–10% quant metadata + runtime buffers).
- LoRA adds: adapters ≈ `2 × r × d × L × 2B` (tiny: rank-16 7B ≈ tens of MB) + adapter grads + optimizer states (AdamW 8-bit ≈ 2 B/trainable-param-ish). Frozen base = no grads/optimizer.
- Full fine-tune adds: grads (same as weights) + Adam states (~8 B/param FP32 m+v, or ~2 B with 8-bit optim) + master weights. Rule: **full-FT ≈ 4–6× inference memory; LoRA ≈ 1.2–1.5×; QLoRA ≈ 0.6–0.8× of 16-bit LoRA.**
- MLX unified-pool formula (digitalapplied): comfortable RAM ≈ weights + activations(batch×seq×hidden) + adapter-train-states + OS headroom (~4GB + browser-tax). **Close Safari-with-30-tabs (4–8GB) before training** — a real, cited troubleshooting step.

### 1.2.3 Framework reality on Mac: MLX-first, MPS-for-porting, llama.cpp-for-inference

| Framework | Memory model | Train? | Verdict (Grade A) |
|-----------|--------------|--------|-------------------|
| **MLX / mlx-lm** (`mlx_lm.lora`, `convert`, `fuse`, `server`) | Unified, zero-copy, no cap | **Yes — LoRA/QLoRA/DoRA built in** | **Default choice.** 6.9k★, commit hours ago (verified 2026-09-07), MLX 0.32.2. 4,255+ pre-converted models in mlx-community (03-2026). |
| **mlx-optiq** (`optiq lora train`) | MLX + sensitivity-aware rank + fused CE | Yes — SFT **and DPO** from one CLI, 8k+ ctx on 24GB | Best DPO-on-Mac path; per-layer rank; NEFTune option. |
| **PyTorch MPS** | CUDA-design on Metal; **~4GB single-tensor cap, OOM past ~2k tokens** (late-2025 study; Grade B) | Technically yes, memory-capped | **Porting fallback only.** "Not viable for large-model" per arxiv 2511.05502. |
| **llama.cpp / Ollama** | GGUF mmap + Metal offload | No (inference-focused) | **Export target**: fuse→GGUF→quant→serve. Not a trainer. |
| **MLC-LLM** | Paged KV | No | Long-context (64–128k) inference complement to MLX. |
| Core ML / Neural Engine | System-managed | No | Ship locked production models, not research iteration. |

### 1.2.4 Throughput expectations (honest ranges, Grade B/C — measure your own baseline)

- 8B LoRA on Mac: ~250–400 tok/s train throughput vs ~800–1,500 tok/s on CUDA (insiderllm). **Plan 2–4× wall-clock vs equivalent CUDA.**
- Inference (above table) is genuinely good — Macs are excellent inference/serve boxes for models that fit.
- **Monday-morning rule (branch8):** run the benchmark script on YOUR hardware first; that tok/s number is your decision metric for local-vs-cloud. Don't decide from blog tables.

---

## 1.3 Modal envelope (serverless CUDA)

### 1.3.1 What Modal is (and isn't)

Modal is **serverless GPU/CPU with per-second billing**: you write Python (`@app.function(gpu=...)`), it builds a container image, runs on NVIDIA datacenter GPUs, and scales to zero. No clusters to babysit, no idle bills. Key load-bearing facts (Grade A — official docs + corroborated guides):

- **GPUs:** T4 (16GB) → L4 (24GB) → A10/A10G (24GB) → L40S (48GB) → A100 40/80GB → H100 80GB → H200 (141GB) → B200/B300. Up to **8 GPUs per function** (4 for A10); multi-node in private beta (as of 07-2026 reports).
- **Billing:** per-second of active compute + small CPU/memory/storage lines; **$30/month free starter credits**; Team $250/mo + $100 credit. **Region pinning can multiply GPU rates ~1.5–1.75×** — the single most-missed cost line.
- **State:** **Modal Volumes** = persistent (checkpoints, datasets, tokenized caches — commit explicitly); container local FS = ephemeral. **Preemption is default** (GPU functions can be preempted; checkpoint + resume or lose work). Cold starts seconds→60s+ (GPU-mem snapshots in alpha for single-GPU fits).
- **Timeouts:** functions have max timeouts (set `timeout=24*HOURS`-class explicitly for training; design checkpoint-resume regardless).
- **Scale patterns:** `.map()` for embarrassingly parallel (scraping, sweeps, eval rollouts); single big function + accelerate/torchrun for multi-GPU training; parameterized classes for per-user LoRA serving (DoppelBot pattern).

### 1.3.2 GPU ladder — rates with source+date (CONFLICTS RECORDED, Grade B — always live-check)

| GPU | VRAM | Per-second | ≈ $/hr @100% | Source + date | Best for |
|-----|------|-----------|--------------|---------------|----------|
| T4 | 16GB | $0.000164 | **$0.59** | costbench/computeprices/spheron, 07–08-2026 | Cheapest smoke tests, small Unsloth runs |
| L4 | 24GB | $0.000222 | **$0.80** | same | 7B QLoRA budget |
| A10/A10G | 24GB | $0.000306 | **$1.10** | same (+Modal-adjacent calc 02-2026) | **Default SFT workhorse**; SLM-pretrain ~15min/<$1 (Modal docs example) |
| L40S | 48GB | $0.000542 | **$1.95** | same | 13–14B comfort, 70B QLoRA attempts |
| A100 40GB | 40GB | $0.000583 | **$2.10** | same | Serious SFT/DPO, FSDP experiments |
| A100 80GB | 80GB | $0.000694 | **$2.50** | same (AI Eng. Academy 10-2025 quoted ~$3.50 — older/higher; region? — recorded) | **Multi-GPU SFT/R2 default** (4× ≈ $10–14/hr depending on quote date) |
| RTX PRO 6000 | 96GB | $0.000842 | **$3.03** | same | Big single-GPU fits |
| H100 80GB | 80GB | $0.001097 | **$3.95** | costbench/computeprices/spheron 07–08-2026 (⚠️ buildmvpfast 02-2026 quoted **$10.00/hr** — stale or different SKU/region; recorded, prefer 2026-mid quotes + live check) | Fastest SFT/GRPO/R2; 70B QLoRA hours |
| H200 | 141GB | $0.001261 | **$4.54** | same | Long-context / 70B+ comfort |
| B200 | 180GB | $0.001736 | **$6.25** | same | Frontier-scale experiments |
| B300 | 288GB | $0.001972 | **$7.10** | same | Flagship (new) |

CPU ≈ $0.047/core-hr; memory ≈ $0.008/GiB-hr; storage free to ~1TB-ish then metered (see Ch.09 for the full bill anatomy).

**Cost intuition anchors (verify live; Grade C for absolutes, A for method):**
- 7B QLoRA SFT (5k examples, Unsloth, 1×A10): **~0.5–2 hrs ≈ $0.55–$2.20.** Often inside the $30 free tier.
- Llama-3.1-8B QLoRA benchmark: Unsloth 3.2h vs Axolotl 5.8h on A100-40GB (spheron 03-2026) → at $2.10/hr ≈ **$6.70 vs $12.20.** Framework choice is a cost choice.
- 70B QLoRA: ~4.2h (Unsloth) vs 6.1h (Axolotl) on big-GPU tier (same source) → H100 @3.95 ≈ **$16.60 vs $24.10.**
- 4×A100-80GB multi-GPU R2/SFT: ~$10–14/hr → a weekend run (20h) ≈ **$200–280.** Budget this before launching.
- SLM-from-scratch (Modal docs pattern): **~15 min on A10G ≈ <$1.** The R1 hello-train.

### 1.3.3 What Modal is best at (vs. Mac) — the split

| Workload | Mac | Modal | Why |
|----------|-----|-------|-----|
| 7–8B QLoRA SFT, small data | ✅ **Best** ($0, quiet) | ✅ cheap | Mac is free if you own it; Modal <$2 |
| 13–32B QLoRA SFT | ✅ if RAM allows | ✅ **Best** (faster) | 2–4× wall-clock difference dominates |
| 70B QLoRA / full-FT 13B | ⚠️ only 96GB+ Macs, tight | ✅ **Best** (A100/H100) | VRAM + throughput |
| Multi-GPU / FSDP / DeepSpeed / long-ctx SP | ❌ no | ✅ **Only option** (Axolotl) | No Mac story |
| DPO/ORPO/KTO | ✅ (mlx-optiq, small) | ✅ **Best** (TRL/Axolotl/Unsloth) | Scale + reference-model VRAM |
| GRPO/online RL + vLLM | ❌ no | ✅ **Only option** | Needs CUDA + vLLM + rollouts |
| R2 continued pretraining | ⚠️ tiny-scale only | ✅ **Best** | Throughput + multi-GPU |
| R1 from scratch ≤1B | ⚠️ possible, slow | ✅ **Best cheap** (A10/T4) | $1–50 experiments |
| R1 from scratch ≥7B | ❌ no | ⚠️ possible, $$$$ | Thousands of GPU-hours; not "Modal's fault," just physics + Chinchilla |
| Inference/serve personal | ✅ **Best** (free, private) | ⚠️ per-second (fine for bursty) | 24/7 serve on Modal = $$ (H100 24/7 ≈ $2.8k/mo); Mac = $0 marginal |

---

## 1.4 The physics: Chinchilla math that kills (or blesses) your plan

**Chinchilla-optimal (Grade A):** `tokens ≈ 20 × params`; `FLOPs ≈ 6 × N × D`. At MFU 30–60% on modern GPUs.

| Model | Chinchilla tokens (20×) | What labs actually do (inference-overtrained) | Rough H100-hours (order of magnitude) | Rough Modal $ (H100 ~$4/hr) |
|-------|------------------------|-----------------------------------------------|--------------------------------------|-----------------------------|
| 100M SLM | 2B | 2–10B | single-digit hours | **$5–40** ✅ |
| 1B | 20B | 20–200B | tens–hundreds of hours | **$100–1,000** ⚠️ |
| 7–8B | ~140–160B | 1–15T (Llama-3.x did ~15T!) | thousands of hours | **$10k–60k+** ❌ (not a side project) |
| 70B | ~1.4T | ~15T | tens of thousands of hours | **$100k+** ❌ |

**Reading this table is the single most important feasibility act.** It says: R1 7B on Modal is *technically possible* and *financially absurd* for an individual; R1 100M–1B is a *great* Modal/Mac project; R3/R4 at any size is cheap because you're training 0.1–1% of params for 1–3 epochs on thousands–millions of examples, not trillions of tokens.

**Data-constrained mixing corollary (arxiv 2605.12715, Grade A-paper/B-practice):** with tiny domain pools (e.g., 26M tokens), only ≤10% domain weight avoids overfit; bigger pools unlock higher weights; **broad filters beat repetition**. For R2: don't crank a 50M-token private corpus to 90% weight — mix with general replay (FineWeb-Edu-class) and cap repetition (~4× is a common danger zone; exact limit is data-dependent — ablate).

---

## 1.5 Base-model selection (the decision that dominates SFT outcomes)

**Rule (Grade A — every fine-tuning guide agrees): pick the base that already performs best on YOUR task pre-tune.** Fine-tuning moves behavior ~10–30%; it doesn't create capability from nothing. Concretely:

1. **Benchmark 2–4 candidate bases on 50–200 of YOUR examples BEFORE training** (the untuned baseline + failure taxonomy — slavadubrov mantra). If none is close, change base or reconsider (RAG? different scale?) — don't "train harder."
2. **Prefer Instruct over Base for R3/R4** unless you're doing R1/R2 or deliberate style-from-scratch (Base + Alpaca-format SFT). Instruct gives you the chat template + refusal/behavior priors; your SFT specializes.
3. **2025–26 open families to shortlist** (all with Unsloth/Axolotl/MLX support per sources): Llama 3.x (incl. 3.1/3.2/3.3), Qwen 2.5/3.x (+Qwen3 MoE 30B-A3B), Mistral/Mixtral, Gemma 3/4, Phi-4, DeepSeek-V3/R1-distills, gpt-oss family. **Check license per family** (Llama community license vs Apache-2.0/MIT for others) — commercial-use implications in Ch.03 §license table.
4. **Size ladder for your platform:** Mac-16GB → 7–8B QLoRA; Mac-32/36GB → 7B-full-LoRA or 14B-QLoRA; Mac-64GB → 30B-QLoRA/14B-full; Mac-128GB → 70B-QLoRA-tight; Modal-A10 → ≤14B QLoRA comfort; Modal-A100/H100 → 70B QLoRA / 13B full-FT.
5. **Context length:** if you need >8k, verify base + framework support (Axolotl SP/ALST; Unsloth long-ctx grad-ckpt; MLX fused-CE/optiq --fused-dpo). Long-ctx is the real VRAM eater (KV/attention ~quadratic in training).

---

## 1.6 Chapter 01 checklist (do this before spending $1 or 1 hour training)

- [ ] I have named my regime (R1/R2/R3/R4) and can say why in one sentence.
- [ ] I have done Chinchilla math for my regime (tokens, GPU-hours, $) and it fits my budget.
- [ ] I have benchmarked 2+ base models on 50–200 of MY examples and picked the best starter.
- [ ] Mac path: my model+method fits in **0.75× my RAM** per §1.2.2 tables.
- [ ] Modal path: I have priced my run (GPU $/hr × hours × region factor) and set up Volumes + checkpointing (Ch.06).
- [ ] I have a held-out eval set (≥100 examples, disjoint from train) BEFORE training (Ch.07).

*Next: Chapter 02 — the battle-tested methods ("works for sure") with runnable recipes per regime.*
