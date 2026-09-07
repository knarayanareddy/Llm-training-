# Chapter 09 — Costs, Decision Matrices & Minimal Hello-Trains
> **RQs:** RQ9 (cost per regime/platform), RQ10 (minimal reproducible hello-train). **Money rule: compute the run BEFORE launching it.** Every table here gives the FORMULA, not just a number — because $/hr moves (region, SKU, date).

---

## 9.1 The cost formulas (memorize these)

```
Modal GPU cost  = $/hr(GPU, region) × hours_active + CPU($0.047/core-hr) + mem($0.008/GiB-hr) + storage(over free TB)
Region-pinned   = base × 1.5–1.75  (verify live — the most-missed line)
Free tier       = −$30/mo starter credits (covers ALL small SFT experiments)
Mac cost        = $0 marginal (amortized hardware + electricity + YOUR wall-clock)
Sweep cost      = configs × hours_each × $/hr  (kill losers early — Modal's early-stopping pattern)
R1 pretrain     ≈ 6·N·D FLOPs ÷ (GPU_FLOPs × MFU 0.3–0.6) × $/hr  (Ch.01 §1.4 table for worked tiers)
```

**$/hr ladder (2026-mid quotes — LIVE-CHECK; conflicts recorded in §1.3.2):**
T4 $0.59 · L4 $0.80 · A10 $1.10 · L40S $1.95 · A100-40 $2.10 · A100-80 $2.50 · RTX-PRO-6000 $3.03 · H100 $3.95 · H200 $4.54 · B200 $6.25 · B300 $7.10.

---

## 9.2 What runs cost (worked examples — Grade C absolutes / A method)

| Run | Config | Time | Math | ≈ $ | Verdict |
|-----|--------|------|------|-----|---------|
| **Hello-SFT (Mac)** | 7B QLoRA, 500 ex, MLX, 16GB Mac | ~30–60 min | $0 | **$0** | Start here if you own the Mac |
| **Hello-SFT (Modal)** | 7B QLoRA, 500 ex, Unsloth, T4 | ~0.5–1h | 1h × $0.59 | **~$0.60** (free-tier) | Start here if no Mac |
| **Real SFT 8B** | 5k ex, Unsloth, A10 | ~0.5–2h | 2h × $1.10 | **~$2.20** | The standard $2 fine-tune |
| **Real SFT 8B (bench)** | Unsloth 3.2h vs Axolotl 5.8h, A100-40 | 3–6h | × $2.10 | **$6.70 vs $12.20** | Framework = budget |
| **SFT 70B QLoRA** | Unsloth vs Axolotl, H100 | 4.2h vs 6.1h | × $3.95 | **$16.60 vs $24.10** | Cheapest 70B-tune alive |
| **DPO on top** | 10–50k pairs, 1ep, A10/A100 | ~1–3× SFT | — | **1–3× your SFT $** | Budget 2× SFT as rule |
| **GRPO reasoning** | 4B + rollouts + vLLM, A100/H100 | hours–days | — | **$10–200+** | Verifier + eval heavy |
| **R2 DAPT 8B** | 1B tokens, 4×A100-80GB | ~10–30h | 20h × ~$12 | **~$240** | Weekend-run class |
| **R1 SLM 100M** | 2–10B tok, A10/T4 | hours | — | **$5–40** | Great learn project |
| **R1 1B** | 20–200B tok, A100/H100 | days | — | **$100–1,000** | Serious project |
| **R1 7B** | 140B+ tok | 1000s hrs | — | **$10k–60k+** | Not a side project |
| **R1 70B** | 1.4T+ tok | 10,000s hrs | — | **$100k+** | Lab territory |
| **12-config sweep** | 8B smoke, T4/A10, 20 min each | 4h GPU-total | 4h × $1.10 | **~$4.40** | Always affordable — do it |
| **Serve 24/7 H100** | inference endpoint | 720h/mo | 720 × $3.95 | **~$2,844/mo** | Don't 24/7 big GPUs; burst or Mac-serve |

**Managed-API context (Grade B):** Together ~$0.48/1M tokens, Fireworks ~$0.50/1M — compare against self-train when data is small and iteration speed matters.

---

## 9.3 Decision matrices

### 9.3.1 Platform decision (Mac vs Modal)

```
Do you own a Mac with ≥16GB unified RAM?
├── NO ──► Modal (T4/A10 hello-trains are <$1, inside free tier)
└── YES ──► Does model×method fit 0.75×RAM (§1.2.2/§5.0)?
            ├── NO ──► Modal (right-size GPU per §9.3.3)
            └── YES ──► Need multi-GPU / FSDP / vLLM / GRPO / big sweeps?
                        ├── YES ──► Modal (no Mac story)
                        └── NO ──► Wall-clock tolerance?
                                    ├── Overnight OK ──► MAC ($0, quiet, private)
                                    └── Need it in 1–2h / many iters ──► Modal H100/A100
```

### 9.3.2 Framework decision (Modal-side; Mac-side = MLX-LM, §2.1)

```
GPUs = 1?
├── YES ──► Model in Unsloth's supported list?
│           ├── YES ──► UNSLOTH (fastest, least VRAM) + TRL trainers
│           └── NO ──► TRL+PEFT (custom) or LLaMA-Factory (coverage+GUI)
└── NO (2–8 / multi-node) ──► AXOLOTL (FSDP2/DeepSpeed/TP/CP/EP, YAML, CI)
                                └── PyTorch-native team / Llama-only / Modal-template? ──► TorchTune
```

### 9.3.3 GPU decision (Modal)

```
Task ──► 7–8B QLoRA smoke/SFT ──► T4 ($0.59) / L4 ($0.80) / A10 ($1.10 default)
      ──► 13–14B QLoRA / 7B full-ish ──► A10 / L40S ($1.95)
      ──► 8B fast / DPO / GRPO-small ──► A100-40 ($2.10)
      ──► 70B QLoRA / 13B full / R2 ──► A100-80 ($2.50) / H100 ($3.95 fast)
      ──► Long-ctx / 70B+ comfort ──► H200 ($4.54) / multi-GPU
      ──► Multi-GPU prod ──► 2–8× A100-80 / H100 (price hours×GPUs×region FIRST)
```

### 9.3.4 Regime decision (one-line each)

- Behavior/format/style change + have pairs → **R3 SFT** (start 300–1k, MLX/Unsloth).
- SFT done + have chosen/rejected → **R4 DPO** (β↓, 1ep); binary feedback → KTO; verifiers → GRPO; no anchor/tiny VRAM → ORPO.
- Base lacks domain KNOWLEDGE + have 100M+ unlabeled tokens → **R2 DAPT** (+replay, Axolotl).
- Learning exercise / research → **R1 ≤1B** (nanoGPT/Modal-template, $1–50).
- Facts missing → **RAG**, not training. Syntax needed → **constrained decoding**, not training.

---

## 9.4 Minimal hello-trains (RQ10 — verify in <1 hr / <$5)

### Hello 1 — Mac SFT (45 min, $0) ✅ DO THIS FIRST (Mac owners)

```bash
# Setup §5.1 (once). Then with 200 templated pairs in data/:
python -m mlx_lm.lora --model mlx-community/Llama-3.2-3B-Instruct-4bit \
  --data ./data --train --iters 300 --batch-size 4 --mask-prompt --adapter-path ./adapters/hello
python -m mlx_lm.generate --model mlx-community/Llama-3.2-3B-Instruct-4bit \
  --adapter-path ./adapters/hello --max-tokens 200 --prompt "Hello-test: <your templated prompt>"
# PASS = adapter files exist + checksums differ from init + 3 samples sane + base-vs-adapter notes in eval/.
```

### Hello 2 — Modal SFT smoke (<30 min, <$1) ✅ DO THIS FIRST (non-Mac / Modal path)

```bash
modal run app.py::train --run-name hello --smoke  # T4, 1% data, 50 steps (§6.2.1 + configs/modal-unsloth-sft.py)
# PASS = loss↓, no OOM, adapter committed to Volume, W&B shows sane grad-norms.
```

### Hello 3 — SLM from scratch (15 min, <$1) (R1 taste)

- Modal `hp_sweep_gpt` pattern (Shakespeare-char, A10G, n_steps≈3000): trains to "recognizably improved" in ~15 min.
- Or nanoGPT/TinyStories on Mac CPU/GPU (100M-class, hours, $0) — the full-ownership path.

### Hello 4 — Export chain (30 min, $0) (Mac)

- §2.1.6: adapter → fused → GGUF → Q4_K_M → Ollama + re-eval each hop. PASS = Q4_K_M within noise of adapter on 20-ex subset.

---

## 9.5 Budget templates (copy-paste planners)

**Solo dev, one 8B SFT + DPO (Modal):** smoke $1 + sweep $5 + SFT $3 + DPO $6 + eval $2 + buffer = **~$20 (inside $30 free tier first month).**
**Domain push, 8B R2+DAPT weekend:** preprocess $3 + 20h×4×A100-80 ($240) + merge/eval $10 = **~$250.** Approve BEFORE launch.
**Mac-first indie:** $0 compute + 2–5 evenings wall-clock; Modal burst (H100) only for 70B/sweeps (**$20–50/mo** typical).

---

## 9.6 Chapter 09 checklist

- [ ] Run cost computed (formula + region check) BEFORE launch; spend alert set.
- [ ] Platform/framework/GPU chosen by matrices (written one-liner why).
- [ ] Hello-train passed on the SAME stack as the real run.
- [ ] Sweep budgeted (it's always affordable — no excuse to skip LR×rank).
- [ ] Off-ramp defined (Mac↔Modal switch criteria: OOM-after-ladder / wall-clock / need-distributed).

*Next: Chapter 10 — every source, graded, with what it contributed (the audit trail).*
