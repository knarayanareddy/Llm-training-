# Chapter 04 — Training Methodology, Step by Step (with Hyperparameter Doctrine)
> **RQs:** RQ6 (hyperparameters + configs). The pipeline: **baseline → data → config → train → monitor → evaluate → iterate → artifact**. Every step has an exit criterion. Hyperparameters below are Unsloth-primary (Grade A) corroborated by TRL/Axolotl/MLX guides (Grade B).

---

## 4.0 The 10-step methodology (overview)

```
STEP 0  DECIDE ...... regime (R1-R4) + platform (Mac/Modal) + budget (Ch.01) ............ exit: one-sentence plan
STEP 1  BASELINE .... 50-200 YOUR examples on 2-4 base models, untuned ................. exit: best base + failure taxonomy
STEP 2  EVAL FIRST .. held-out (≥100) + canary (1%) + task harness + rubric ............ exit: eval frozen BEFORE training
STEP 3  DATA ........ curate per Ch.03 (template, dedup, decontam, mix) ................ exit: datasheet + train/valid/canary splits
STEP 4  CONFIG ...... framework + hyperparams (§4.2) + seed + artifact plan ............ exit: config file committed
STEP 5  SMOKE ....... 10-50 steps, 1% data, tiny/cheap GPU .............................. exit: loss moves, no OOM, adapter non-empty
STEP 6  TRAIN ....... full run with monitoring (§4.3) + checkpointing .................. exit: checkpoints + logs complete
STEP 7  EVAL ........ base-vs-tuned on frozen eval + ablations ......................... exit: measured delta (task metric, not vibes)
STEP 8  ALIGN ....... (if R4) SFT→DPO/KTO/GRPO per Ch.07 ............................... exit: preference metrics + refusal/capability check
STEP 9  ARTIFACT .... adapter→fused→quant→serve, validated at EACH hop ................. exit: shipped model + model card
```

**The three laws (Grade A — every guide):**
1. **Eval before train.** The eval set is frozen before step 6. No peeking, no tuning-on-test, no "one more tweak against the benchmark."
2. **Baseline before method.** If the untuned base + good prompting/RAG already passes, DON'T train. Retrieval manages facts; decoding manages syntax; SFT manages behavior.
3. **One variable per run.** Change LR *or* rank *or* data — never all three — or your ablations are confetti.

---

## 4.1 Steps in detail

### STEP 0 — Decide (1 hour, saves $100s)

Fill this and commit it (`plan.md`):
- Regime + why (one sentence). Platform + why (fits-0.75-RAM? needs-multi-GPU? needs-vLLM?).
- Budget: Modal $/hr × hours × region-factor (Ch.09) or Mac wall-clock tolerance.
- Success metric + threshold ("support-macro-F1 ≥ 0.82 on frozen 200-ex eval, format-valid ≥ 99%").
- Stop rule ("stop if canary gap >1.5× or 3 runs without +2pp").

### STEP 1 — Baseline (the most-skipped, highest-ROI step)

- Take 50–200 representative examples (stratified: intents × difficulty × length).
- Run 2–4 base models (e.g., Llama-3.1-8B-Inst, Qwen2.5-7B-Inst, Mistral-7B-Inst, Phi-4) with a GOOD prompt (template-correct, few-shot if that's production).
- Score with your rubric (exact-match / judge / human). Write the **failure taxonomy**: which categories fail, how (wrong facts? wrong format? verbose? refusal? tool-JSON invalid?).
- **Decision:** if failures are FACTS → RAG/retrieval (not SFT). If SYNTAX → constrained decoding/grammars. If BEHAVIOR (tone, format, domain style, tool habits) → SFT. (slavadubrov mantra, Grade A.)

### STEP 2 — Eval first (freeze it)

- **Held-out:** ≥100 examples (200–500 better), disjoint from train by construction + verified by n-gram + embedding (Ch.03 §3.4).
- **Canary:** 1% random slice, trained NEVER, checked EVERY eval (gap >1.5× train-loss → overfit alarm).
- **Task harness:** executable checks (format validators, unit tests, tool-schema parsers, reference answers) — not just "LLM says 8/10."
- **Rubric:** for judge/human scoring, write criteria + scale + examples BEFORE seeing outputs.
- **Contamination note:** public suites (MMLU et al.) are 29–92% contaminated (Ch.07) — use MMLU-CF-class or your private set for decisions; public suites for rough orientation only.
- Freeze: `eval/v1/` + hash + date. New eval version = new directory, never edit-in-place.

### STEP 3 — Data (Ch.03 full; the methodology slice)

- SFT: 300–1k v1 (niche) → 5–100k (broad). Template-canonical, masked (assistant-only), deduped (0.9), decontaminated, stratified.
- Preference: 10k+ pairs ( hard/medium), consistent judge, on-policy mix.
- R2: domain + replay, weights by pool size, repetition ≤4×.
- R1: Chinchilla tokens, DCLM-class filtering, proxy-ablated mix.
- Exit: `datasheet.md` + `train.jsonl / valid.jsonl / canary.jsonl` + decontam report.

### STEP 4 — Config (the hyperparameter doctrine — §4.2 tables)

- Choose framework (Ch.02 map), write the FULL config (YAML/CLI/script), pin versions (framework, transformers, peft, trl, CUDA/MLX), set seed (42/3407), plan artifacts (adapter → fused → GGUF → quant).
- Commit the config. The config is a scientific instrument; uncommitted configs are rumors.

### STEP 5 — Smoke test (15–60 min, <$2)

- 1% data, 10–50 steps, cheapest viable GPU (T4/A10 or your Mac).
- Checks: loss decreases (not NaN/inf); peak mem < budget; throughput plausible (tok/s within 2× of §1 expectations); adapter files exist + NON-IDENTICAL to init (checksum/Σ|Δ|, NOT np.allclose — Unsloth #3035); generate 3 samples (no garbage/repetition).
- **Kill criteria:** OOM (apply ladder, §2.1.3/§2.2.3), flat loss (LR ×3 or check masking!), NaN (LR ÷3, check data for garbage/empty).

### STEP 6 — Train (monitor like a hawk — §4.3)

- Full data, full steps, checkpoint every N steps + best-on-valid, W&B/TensorBoard logging, preemption-resume armed (Modal).
- Watch: loss curve (smooth ↓), grad-norm (stable, no explosions), LR schedule (warmup→decay), eval/canary every K steps (task metric, not just loss), GPU util + mem (if util <50%, raise batch/packing).
- **Early-stop on TASK metric plateau + canary gap**, not on "loss still falling" (loss falls into overfit).

### STEP 7 — Evaluate (base vs tuned, ablated)

- Same frozen eval, same harness, base-vs-tuned side-by-side + per-category deltas + significance sense (n≥100; report CIs or at least raw counts).
- Ablations that matter: template-correct vs not (expect big), masked vs unmasked, rank 8 vs 32, 1 vs 3 epochs, data-v1 vs data-v2. One variable each.
- **Ship threshold:** must beat BASELINE by your Step-0 margin on the TASK metric with no capability collapse (spot-check general tasks: math/code/follow-up if you SFT'd narrowly).

### STEP 8 — Align (R4; Ch.07 full)

- SFT → DPO (pairs, β swept SMALL: 0.01–0.2) / KTO (binary) / ORPO (no-ref) / GRPO (verifiable). Watch reward-margin (must widen), refusal-rate (must not explode), capability spot-checks (replay buffer if collapse).
- Never DPO a raw base; never skip the SFT anchor (unless ORPO-by-design).

### STEP 9 — Artifact (validate EVERY hop)

- adapter → fused → GGUF → Q4_K_M → served. Re-run frozen eval at EACH hop (merge-shock + quant-drift are real). Write model card (base, data, config, evals, license, limits). Version everything.

---

## 4.2 Hyperparameter doctrine (the tables)

### 4.2.1 SFT LoRA/QLoRA — Unsloth-primary (Grade A) + cross-stack notes

| Hyperparam | Start (Unsloth/CUDA) | Mac MLX-LM equivalent | Range / rule | What goes wrong at extremes |
|------------|---------------------|----------------------|--------------|---------------------------|
| **Learning rate** | **2e-4** | **1e-5** (different stack/scale!) | SFT 5e-6…2e-4; RL 5e-6; full-FT lower | Too high: spikes/divergence/NaN. Too low: flat loss, underfit — or paradoxical overfit (Unsloth doc). |
| **Epochs** | **1–3** (rarely >2) | iters ≈ epochs×N/bs (300–600 for 200–500 ex) | >3 = diminishing + overfit | More epochs on small data = memorization theater. |
| **Rank r** | **16** (8 fast / 32–128 complex) | 8 (4 tight / 16 quality) | 8–128 CUDA; 4–16 Mac | Too high on small data = overfit + mem. Too low on complex = underfit. |
| **Alpha** | **= r** (or 2r aggressive) | (framework default) | α/r sets update strength | 2r learns harder; rsLoRA (α/√r) stabilizes high ranks. |
| **Target modules** | **ALL linear** (q,k,v,o,gate,up,down) | num-layers (16→8→4 = capacity ladder) | All > attention-only (research-backed) | Attention-only saves little, costs quality. |
| **Dropout** | **0** (0.05–0.1 if overfit) | (default) | Unreliable for short runs (arxiv 2410.09692) | Non-zero slows Unsloth's optimized path slightly. |
| **Weight decay** | **0.01** (≤0.1) | 0.01 (AdamW) | Don't go large | Large wd crushes adapter learning. |
| **Warmup** | **5–10% steps** | (default) | Cosine/linear + 10% warmup + 20% cooldown (practitioner+) | No warmup + high LR = early spikes. |
| **Scheduler** | **linear or cosine** | (default) | cosine for long runs | — |
| **Effective batch** | **16** (2×8 = bs×accum) | bs 4→2→1 (no accum knob; use iters) | 4–16 SFT; 256K–8M tokens pretrain | Too small = noisy; too big = mem + generalization dip. |
| **Optimizer** | **paged_adamw_8bit** / adamw_8bit | AdamW | 8-bit saves mem, ~same quality | Full-precision Adam on 70B = OOM. |
| **Precision** | bf16 (if supported) else fp16 | (MLX-managed) | bf16 > fp16 (no loss-scaling pain) | fp16 + high LR = overflow. |
| **Grad-ckpt** | **"unsloth"** (−30% mem, long-ctx) | --grad-checkpoint (ON when tight) | Always ON if mem-bound | ~20–30% slower. Worth it. |
| **Seq len** | 2048 (task-fit) | 512–1k typical | Long = VRAM²-ish; plan (SP/packing/fused-CE) | Truncation without a plan = silent data loss. |
| **Packing** | False default; True = faster + more VRAM | (n/a) | Only with boundary masking | Unmasked packing = cross-doc contamination. |
| **Seed** | 3407 / 42 | (set) | Fixed, logged | Unseeded = unreproducible. |
| **NEFTune α** | off (SFT-only; 5–15 per paper) | optiq flag | Small gains on some tasks | Can noise small-data runs; ablate. |
| **Label smoothing** | 0 default; try if overconfident | — | Practitioner suggestion (Grade C) | Can soften exact-format tasks; ablate. |

**LR cross-stack warning (Grade A logic, B numbers):** Unsloth-2e-4 vs MLX-1e-5 differ by 20× because optimizer parametrization, batch/iters semantics, and precision paths differ. **Never transplant an LR across stacks.** Start at the stack's doctrine, then bracket (×3 / ÷3) on smoke runs.

### 4.2.2 DPO/alignment starters (Grade B — sweep, don't worship)

| Param | Start | Sweep | Signal |
|-------|-------|-------|--------|
| β (DPO KL) | 0.1 (TRL default) | **0.01–0.2, downward first** (HF sweep: 0.01 best on Zephyr-7B) | Terse/evasive → β too high. No margin widening → data or β too low/high; inspect pairs. |
| LR (DPO/GRPO) | 5e-6 | 1e-6…1e-5 | RL-LR above SFT-LR = instability. |
| Epochs | 1 | 1–3 | Preference overfit = style collapse; watch diversity. |
| Ref model | SFT anchor (frozen) | (ORPO: none) | DPO-without-good-SFT-anchor = drift. |
| Data | 10k+ pairs (50–100k comfort) | hard/medium-heavy | Easy-only pairs = no learning; near-tie pairs = noise. |

### 4.2.3 Pretraining starters (R1/R2; Grade B — standard lineage)

| Param | Rule | Note |
|-------|------|------|
| Peak LR | ∝ 1/size (100M ~3–6e-4 … 1B ~3e-4 … 7B ~1–3e-4) | Cosine decay to ~10% peak |
| Warmup | 0.5–1% of steps | Longer warmup for larger runs |
| Batch | 256K–8M tokens by size | Bigger models, bigger batches |
| Clip | grad-norm 1.0 | Non-negotiable at scale |
| Precision | bf16 + (FSDP/DeepSpeed @multi-GPU) | fp32 master weights |
| MFU target | 30–60% | Below 30% = config/perf bug |
| Tokens | Chinchilla 20× (compute-opt) → 5–10× more (inference-opt) | Repetition ≤4×; broad-filter > repeat |

---

## 4.3 Monitoring — what to watch and what it means (Grade A patterns)

| Signal | Healthy | Sick | Action |
|--------|---------|------|--------|
| Train loss | Smooth ↓, then flatten | Flat from step 0 | LR×3, check masking (zero-token bug!), check data rendering |
| Train loss | — | Spikes / NaN / inf | LR÷3, clip grads, scan data for garbage (empty, huge, binary), check precision |
| Grad norm | Stable band | Exploding / vanishing | Clip 1.0, LR↓, check data; (PPO/GRPO: check reward scale) |
| Valid loss | Tracks train w/ small gap | Diverges ↑ while train ↓ | **Overfit: stop.** More data/augment, wd↑, epochs↓, rank↓, dropout>0 |
| Canary gap | <1.5× train | >1.5× | Stop. Same as above. Trust canary over valid if valid is stale. |
| Task metric | ↑ then plateau | ↓ while loss ↓ | **Wrong objective/latent overfit — stop, inspect, re-weight data** |
| GPU util / mem | util 60–95%, mem <90% | util <50% | Raise batch/packing/seq-len (throughput left on table) |
| Time/iter | stable | growing | Swap/throttle/preemption-adjacent — stop, cool, checkpoint, resume |
| Samples (eyeball 3–5) | sane, on-format | garbage/repetition/empty | Stop immediately — data or template bug (Ch.08 #1–2) |

**Logging stack (Grade A-practice):** W&B or TensorBoard (loss/LR/grad-norm/mem/util), terminal `tee` to run log, checkpoints every N steps + best-on-valid, eval printouts committed per run. **Modal:** + preemption-resume armed (Ch.06 §6.8); **Mac:** + Activity Monitor peak-mem note.

## 4.4 Iteration protocol (how runs compound — Grade A-practice)

1. **One variable per run** (LR *or* rank *or* data-version). Log: config-hash + data-hash + seed + eval-version + base-vs-tuned deltas.
2. **Run order:** smoke → LR bracket (÷3/×3) → rank (8/16/32) → epochs (1/2/3) → data-v2 (harder/diverse/cleaner) → method-change (LoRA→DoRA, packing, NEFTune) → alignment (β↓, KTO-try).
3. **Kill rules:** 3 runs without +2pp on task metric → change DATA (not hyperparams); canary gap >1.5× twice → shrink rank/epochs, grow data; capability collapse → replay + rollback.
4. **Ship rule:** beats Step-0 baseline margin on FROZEN task metric + harness green + no collapse + every artifact hop re-evaluated + model card written.

## 4.5 Chapter 04 checklist

- [ ] 10 steps followed in order; eval frozen before train; baseline + failure taxonomy exist.
- [ ] Hyperparams from §4.2 for YOUR stack (no transplants); smoke bracketed LR.
- [ ] Monitoring table taped up; early-stop on task-metric + canary, not loss.
- [ ] Iteration log complete (one variable/run); ship rule satisfied with margins recorded.

*Next: Chapter 05 — the Apple Silicon playbook.*