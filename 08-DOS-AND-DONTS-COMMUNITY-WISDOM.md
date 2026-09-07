# Chapter 08 — Dos and Don'ts + Community Wisdom (the Silent-Bug Field Guide)
> **RQs:** RQ8 (tacit knowledge). **Grades here skew B/C** (practitioner reports) — each item has a DETECTION so you can verify locally instead of trusting anyone. Sources: Soup repo, Unsloth docs/issues, Modal DoppelBot, substack/medium practitioners, Reddit, X posts, framework comparisons.

---

## 8.0 The 12 silent killers (read before every run)

| # | Killer | What happens | Detection (how to catch it) | Fix | Grade |
|---|--------|--------------|----------------------------|-----|-------|
| 1 | **Train/inference template mismatch** | Model never saw infer-tokens in train positions → improvisation/hallucination/repetition; small models collapse hardest | `print(tok.chat_template)`; render 3 train examples + 3 infer prompts side-by-side — byte-compare scaffolds, BOS/EOS, role names | Render train WITH `apply_chat_template` (same `add_generation_prompt` semantics as inference); pin template version | B (multi-source) |
| 2 | **Masking on zero tokens** | "Assistant-only" mask built wrong (BatchEncoding-not-dict class bug) → trains on nothing/prompt; loss looks NORMAL | Assert masked-token count >0 per batch; log `n_masked/n_total` every step; smoke-run loss must differ masked-vs-unmasked | Fix mask construction; add the assertion to every trainer; checksums on adapters (below) | B (Soup + Unsloth-#3035 convergent) |
| 3 | **Unmasked packing** | Cross-document attention/leakage; format bleed; inflated loss smoothness | Toggle packing off: if metrics jump, packing was guilty; inspect packed boundaries in 5 samples | Pack only with boundary masking (or packing off for SFT) | B |
| 4 | **Quantization silently off/wrong** | `4bit→none` rewrite (Apple-Silicon report) or NF4-wrong-gradients (>165MiB/layer report): healthy loss, wrong model | Log effective dtype/quant per layer at load; checksums pre/post; compare 50-sample outputs quant-vs-base before training | Pin quant path; verify, don't assume; re-verify after every lib upgrade | C+ (Soup-specific, falsifiable) |
| 5 | **np.allclose adapter check** | Misses small-but-real LoRA-A updates → "training did nothing" false alarm (or inverse complacency) | Use checksum/MD5, Σ\|Δ\|, mean/var stats, `np.array_equal` | Replace allclose with the above (Unsloth doc) | A (Unsloth-primary) |
| 6 | **β too high (DPO)** | Terse/evasive/refusal-y; capability dips | Refusal-rate + length + capability spot-checks per eval | Sweep β DOWN (0.1→0.01); SFT replay | A/B (HF sweep) |
| 7 | **Leakage → rosy scores** | Web-mined train overlaps eval; near-perfect valid, poor reality | n-gram + embedding train-vs-eval scan (Ch.07 §7.5); canary gap | Remove hits; private evals; decontam report | A (JHU/MMLU-CF) |
| 8 | **Val-loss theater** | Stop/ship on falling loss while task metric plateaus/collapses | Task harness every eval; stop on TASK metric + canary gap | Harness-gated promotion (Ch.07) | A |
| 9 | **Merge/quant shock** | Fused/GGUF drifts format/harness vs adapter | Re-eval EVERY hop (adapter→fused→GGUF→quant) | Keep adapter; re-fuse with pinned libs; adjust merge | B |
| 10 | **LR transplant across stacks** | CUDA-2e-4 on MLX (or reverse) → divergence or flatline | Smoke-bracket LR (×3/÷3) on every new stack | Use the stack's doctrine (Ch.04), then bracket | A (logic) |
| 11 | **No-preemption plan (Modal)** | 6-hour run dies at 5:50, nothing committed | Chaos-test: kill a smoke run mid-way; resume must work | Checkpoint + commit + resume-from-latest (Ch.06 §6.8) | A |
| 12 | **Region-multiplier surprise** | $3.95/H100 becomes ~$6.90 pinned | Check invoice line + region flag BEFORE big runs | Unpin or budget 1.75× (Ch.09) | B |

---

## 8.1 Dos (the discipline list — Grade A/B)

1. **Do baseline first** (50–200 ex, 2–4 bases, failure taxonomy). The highest-ROI hour in the project.
2. **Do freeze eval before train** (held-out + canary + harness + rubric, versioned + hashed).
3. **Do start small** (300–1k excellent SFT ex; 10k DPO pairs; smoke on T4/Mac) — scale what works.
4. **Do template-canonical everything** (train = inference, byte-identical scaffolds).
5. **Do mask responses-only for chat SFT** (and ASSERT masked>0).
6. **Do target all-linear LoRA** (q,k,v,o,gate,up,down) unless VRAM forces less.
7. **Do 1–3 epochs, eff-batch ~16, warmup 5–10%, seed fixed, config committed.**
8. **Do sweep β downward + try KTO** for every DPO project.
9. **Do dedup + decontaminate + datasheet** (Ch.03 pipeline — no waivers without written reason).
10. **Do checkpoint + commit + resume-test** (Modal) / versioned adapters + logs (Mac).
11. **Do re-eval every artifact hop** (adapter→fused→GGUF→quant→served).
12. **Do replay general data** (5–25%) in every narrow stage (anti-collapse).
13. **Do measure YOUR tok/s, $/run, and task deltas** — blog numbers are orientation, yours are decisions.
14. **Do write the model card** (base, data, config, evals, license, limits) — future-you + auditors + users need it.
15. **Do keep private evals PRIVATE** (no third-party prompts, no public repos).

## 8.2 Don'ts (the wall of shame — Grade A/B/C as marked)

1. **Don't pretrain 7B+ as a side project** (Chinchilla math — A). Do SLM-≤1B or fine-tune.
2. **Don't SFT for facts** (use RAG) **or syntax** (use constrained decoding) — SFT is for BEHAVIOR (A).
3. **Don't train without a baseline** (you'll "improve" a model that was already fine — or broken beyond SFT).
4. **Don't tune on your test set** (peek once = eval is dead; version + freeze).
5. **Don't trust loss curves alone** (zero-token masks, wrong gradients, and leakage all look healthy — B).
6. **Don't run >3 epochs on small data** hoping for magic (memorization theater — A/B).
7. **Don't crank tiny-domain weight to 90%** (≤10–30% if pool small; broad-filter > repeat — A-paper).
8. **Don't merge/quantize/deploy without re-eval** (shock is real — B).
9. **Don't transplant hyperparams across stacks** (MLX⇄CUDA LRs differ 20× — A-logic).
10. **Don't skip the smoke run** ($0.50 now vs $50 oops — A-practice).
11. **Don't leave Modal runs uncheckpointed** (preemption is default — A).
12. **Don't pin regions without budgeting 1.75×** (B).
13. **Don't train on secrets/PII/raw user data** (memorization leaks at inference — A).
14. **Don't ship template-fragile models** (test 3 template variants + edge prompts before release — B).
15. **Don't believe speedups without reproductions** (2–5×/7–12×/70%-less = H until YOUR benchmark confirms — H).

## 8.3 Community voices (attributed, graded)

- **Unsloth docs (A-primary):** "LoRA can match full-FT while using 4× less VRAM"; target-all-linear "crucial"; dropout-0 optimized; grad-accum now equivalent (bugfix blog); verify adapters via checksum/Σ|Δ|/stats, NOT allclose (#3035).
- **Unsloth X (C):** LoRA-hyperparameters guide (LR/epochs/rank/over-vs-underfit) — fetched + used as Ch.04 backbone (the DOC is A; the post is a pointer).
- **Modal DoppelBot team (A-patterns):** terse-data→min-length fix; small-sample→~200-step overfit; torchtune-LoRA + vLLM-LoRA-serve; honest "haven't swept hyperparams" (SOTA gap, not shame).
- **Soup repo (C+/B-falsifiable):** zero-token mask, silent 4bit→none, NF4 wrong-gradients — the silent-bug trinity; layer-streaming 8B-on-4GB (verify locally); reward-calibration moat (refuses unverifiable rewards).
- **Teodor/substack (B):** "chat template is a hard contract"; small models can't compensate; templates change silently across versions — print + byte-compare.
- **Tabers77 blueprint (B):** test-driven fine-tuning; SFT→DPO/ORPO TRL/PEFT; template/leakage/overfit pitfalls; 2-evening 1×24GB plan (300–1k ex, 1–2 epochs, eval every ~200 steps).
- **Sivaro practitioner (C+):** 500-deduped start; wd-on-adapters; canary-gap>1.5×→stop; cosine+cooldown; task-metrics-not-valloss; "disciplined processes > massive datasets" (100+ client models claim — unverifiable, plausible).
- **Akshay X (C):** RunPod+Unsloth+SGLang production loop; gpt-oss-20B+LoRA on 4090; merge-16-bit; serve — corroborates 20B-on-4090 class.
- **NVIDIA blog via Unsloth X (B-existence):** beginner Unsloth guide (LoRA/FFT/RL, data+VRAM sizing, DGX Spark/RTX local) — vendor-validated on-ramp.
- **Reddit LocalLLaMA (B-pattern):** MLX fuse→GGUF→Ollama chain (+`--vocab-type hfft` gotcha) — 2024-old, pattern-stable, re-confirmed 2025–26.
- **Framework verbatims (A-ranking):** "Unsloth wins single-GPU speed+context; multi-GPU is its documented gap" / "Axolotl ships the deepest parallelism matrix" / "TRL is the primitive layer others wrap" / "LLaMA-Factory breaks at the UI boundary" (marktechpost 07-2026).

## 8.4 Pre-flight card (tape to your monitor)

```
[ ] Regime named? Baseline measured? Eval frozen+versioned?
[ ] Data templated==inference? Masked>0 asserted? Deduped? Decontaminated? Datasheet?
[ ] Config committed? Seed set? Versions pinned? Artifact plan (adapter→fused→GGUF→quant)?
[ ] Smoke passed (loss↓, mem OK, adapter≠init, 3 samples sane)?
[ ] (Modal) Volume+secrets+timeout+checkpoint+resume-test+spend-alert+region-check?
[ ] (Mac) Peak<75% RAM? Apps closed? Plugged in? Ladder ready?
[ ] Eval: harness + held-out + canary + rubric; stop rule written?
[ ] Ship: every hop re-evaluated? Model card? Private evals still private?
```

*Next: Chapter 09 — costs, decision matrices, and the minimal hello-trains.*
