# Chapter 07 — Alignment (SFT→DPO/GRPO) + Evaluation + Safety/Decontamination
> **RQs:** RQ7 (evaluate + when to stop), R4-depth (alignment). **Order of operations is load-bearing: SFT → preference → (verifiable RL) → merge (optional).** Never DPO a raw base (unless ORPO-by-design).

---

## 7.1 The post-training stack (2026 consensus — Grade A structure)

```
BASE (pretrained, unaligned)
  └─► SFT (10k–1M pairs; Ch.02–04) ──► chat model (follows instructions, still unaligned)
        └─► PEFT adapters already applied (LoRA/QLoRA/DoRA — the SFT WAS parameter-efficient)
              └─► ALIGNMENT ──► DPO/SimPO (general preference) ──► GRPO/DAPO (verifiable reasoning) ──► aligned model
                    └─► (optional) MERGE — TIES/DARE combine specialists into one
```

**What each layer fixes:** SFT = behavior/format/task. DPO-class = preference/style/safety-shape. GRPO-class = reasoning correctness (math/code/logic). Merging = capability union. Skipping SFT and "just doing DPO" fails because there's no behavioral anchor (the ref model IS the SFT model).

---

## 7.2 Choosing the alignment algorithm (flowchart — Grade B, spheron + decodethefuture convergent)

```
Do you have (prompt, chosen, rejected) triplets?
├── NO ──► Binary thumbs up/down only? ──► YES: KTO
│           └── NO ──► Verifiable reward (tests, math checker)? ──► YES: GRPO ──► NO: collect pairs first
└── YES ──► Multi-turn / long-horizon credit assignment?
            ├── YES ──► Multi-node RLHF infra + team? ──► YES: PPO + trained RM ──► NO: start DPO, revisit PPO at ceiling
            └── NO ──► DPO (default) or IPO (more conservative) or SimPO (2026 production alt)
                        └── No strong SFT anchor / tiny VRAM / want 1-pass? ──► ORPO
```

**Comparison (Grade B — decodethefuture table + TRL/Axolotl/Unsloth coverage):**

| Method | Models in memory | Data | Compute | Best for | Framework |
|--------|-----------------|------|---------|----------|-----------|
| PPO RLHF | 4 (policy, ref, reward, critic) | pairs + rollouts | very high | Frontier labs, max quality | TRL (+Axolotl pipe) |
| **DPO** | 2 (policy, ref) | pairs (static) | **low — the default** | Most teams 2026 | TRL/Axolotl/Unsloth/mlx-optiq |
| IPO | 2 | pairs | low | Conservative regularization | TRL/Axolotl |
| SimPO | 2 (len-norm, no ref in some impls) | pairs | low | 2026 production alt | TRL/Unsloth |
| KTO | 2 | binary labels | low | Noisy/production feedback | TRL/Axolotl |
| **ORPO** | **1 (no ref!)** | pairs (merged w/ SFT loss) | very low | No anchor / small VRAM / 1-pass | TRL/Axolotl/Soup-templates |
| GRPO | 2 (no critic; group-relative) | verifiable rewards | medium | Reasoning (math/code) | TRL/open-r1/Unsloth/Axolotl-async |
| DAPO | 1 (no KL) | verifiable | medium | Scaled reasoning | TRL-class |
| CAI/R LAIF | 4-class | principles + AI pairs | high | Safety at scale | custom |

**Data volumes (Grade B):** DPO meaningful ≥10k pairs, comfort 50–100k; RM 50–500k; InstructGPT reference 33k pairs + 13k demos. Quality pattern: **hard/medium prompts dominate effective sets** (ICLR-2026); judge consistent + calibrated; chosen/rejected gap meaningful; on-policy mix (your SFT model's own samples judged) + off-policy (frontier contrast).

---

## 7.3 DPO protocol (the one to copy — Grade A/B)

### 7.3.1 Recipe (TRL; Axolotl/Unsloth equivalents in Ch.02/Ch.06)

```python
from trl import DPOTrainer
dpo = DPOTrainer(model=model, ref_model=None,  # PEFT handles ref automatically
                 beta=0.1,  # START; then sweep DOWN (0.01–0.2) — HF sweep: 0.01 best on Zephyr-7B
                 train_dataset=pref_ds, tokenizer=tok,
                 args={"output_dir": "./dpo-out", "num_train_epochs": 1})  # 1 epoch start
dpo.train()
```
- LR 5e-6 (RL-scale, NOT 2e-4); 1 epoch; same template/masking discipline as SFT.
- Mac: mlx-optiq `--method dpo --mount-adapter ./sft --dpo-beta 0.1 --fused-dpo` (Ch.05 §5.3).

### 7.3.2 What to watch (DPO-specific signals — Grade A patterns)

| Signal | Healthy | Sick | Fix |
|--------|---------|------|-----|
| Reward margin (chosen−rejected logp-gap) | Widens steadily | Flat/never widens | **Data problem** (inconsistent/noisy pairs, near-ties) — fix pairs, not hyperparams |
| Output length/style | Stable, on-brief | Terse/evasive/refusal-y | β too high → ↓β; or interleave fresh SFT steps |
| Capability spot-check | Holds (math/code/follow-up) | Collapse ("can't do math after DPO") | Replay buffer (mix SFT data into DPO), ↓β, fewer steps |
| Diversity | Holds | Mode collapse (same phrases) | Fewer epochs, more diverse pairs, ↓β |

### 7.3.3 β doctrine (Grade A-fact/B-generality)

- HF alignment-handbook sweep (primary): β ∈ 0.01–0.9, best 0.01 across DPO/IPO/KTO on Zephyr-7B-SFT; KTO-paired beat DPO in most settings.
- **Operational rule: sweep β DOWNWARD from 0.1 (0.1 → 0.05 → 0.02 → 0.01), and try KTO-paired as a matter of routine.** Default-0.1-blindly is a 2024 habit.

### 7.3.4 ORPO / KTO / GRPO notes

- **ORPO:** single-model (no ref) SFT+preference joint loss — use when no good SFT anchor exists or VRAM is minimal; verify against SFT→DPO on YOUR eval (no universal winner).
- **KTO:** binary (thumbs) data, robust to noise — the production-feedback algorithm; paired-KTO surprisingly strong (HF sweep).
- **GRPO:** needs VERIFIERS (unit tests, math checkers, regex/format validators) + rollout infra (vLLM + TRL/open-r1/Unsloth/Axolotl-async on Modal; NOT a Mac workload). Pre-finetune formatting first (else GRPO burns budget learning format — Unsloth Qwen3 note). Custom templates beyond "think" allowed. 75%-reasoning/25%-general mix preserves base reasoning (Unsloth Qwen3 doctrine).

---

## 7.4 Evaluation — the harness that prevents self-deception

### 7.4.1 The 4-layer eval stack (build all four — Grade A)

1. **Task harness (executable truth):** format validators, unit tests, tool-schema parsers, exact-match/reference checks. Deterministic, cheap, runnable every K steps. **This is the promotion gate.**
2. **Held-out + canary (generalization truth):** ≥100 frozen held-out (stratified) + 1% canary (gap>1.5× → overfit). Never trained on, n-gram + embedding verified.
3. **Judge/human (quality truth):** rubric-scored (criteria + scale + examples, written pre-outputs); calibrated LLM-judge (spot-checked vs human on 50+ cases; report agreement); human eval for ship decisions.
4. **Public suites (orientation only):** MMLU-CF > MMLU (contamination, §7.5); HumanEval (code) + SWE-Bench (real SWE — harder to game); IFEval (instruction-following); MT-Bench (chat). **Never promote on public-suite deltas alone.**

### 7.4.2 Metrics that matter (by task shape)

| Task | Primary | Secondary | Red flag |
|------|---------|-----------|----------|
| Classification/extraction | macro-F1 / exact-match | per-class F1 (rare classes!) | High accuracy + collapsed rare-class F1 |
| QA / support | rubric score + citation/format-valid% | canary gap, length drift | Verbose-but-wrong (judge-only eval hides this — keep harness) |
| Code | pass@k (tests) + SWE-style | HumanEval (orientation) | HumanEval↑ + tests→ (overfit to benchmark shape) |
| Math/reasoning | verifier pass + regex-graded accuracy | reasoning-length stability | Correct-answer + broken-chain (grade the chain, not just the answer) |
| Chat/style | rubric + preference win-rate vs SFT | refusal-rate, diversity | Win-rate↑ + capability↓ (alignment tax — replay!) |
| Tool-use | schema-valid% + task-success% | arg-accuracy | Free-text SFT degraded tools (include tool exemplars!) |

### 7.4.3 Eval discipline (rules — Grade A)

- Frozen BEFORE training; versioned (`eval/v1/` + hash); never edited in place.
- Base-vs-tuned side-by-side, per-category deltas, n≥100 (report counts/CIs, not just %).
- Re-run at EVERY artifact hop (adapter → fused → GGUF → quant → served).
- Task-metric plateau + canary gap = stop (not "loss still falling").
- One variable per run; log everything (config hash + data hash + seed + eval version).

---

## 7.5 Contamination — assume it, detect it, report it (Grade A/B)

- **Scale of the problem:** MMLU 29.1% contaminated, C-Eval 45.8%, multilingual to 91.8% (JHU NAACL'24); Llama-2/MMLU 16% overlap (Meta); GPT-4/34-exams 9 exams 20%+ (OpenAI); Mistral −13pp on clean GSM8K mirror; ITD removes 22.9% MMLU inflation; MMLU-CF (ACL'25, Microsoft, 20k fresh/14 fields) changed SCORES and RANKINGS vs MMLU on 40+ LLMs.
- **Your protocol:** (1) n-gram (13-class) + embedding (≥0.9 review) scan of train vs ALL evals (yours + any public suite you cite); (2) remove/quarantine hits; (3) keep `decontam_report.md` (hits, action, before/after deltas); (4) prefer MMLU-CF-class / private sets for decisions; (5) private/canary evals stay PRIVATE (never in prompts to third-party APIs, never in public repos).
- **Leakage theater red flags:** suspiciously fast convergence to near-perfect valid; valid≈train ≫ held-out-canary; great public-suite + poor task-harness.

---

## 7.6 Safety, refusals & the alignment tax (Grade B)

- **Over-alignment:** heavy-DPO/high-β → "I cannot help with that" on benign requests. Fix: ↓β, SFT replay, refusal-calibration data (benign edge cases WITH helpful answers).
- **Under-alignment:** SFT-only → format-follows but no safety/preference shape. Fix: add DPO/KTO with safety-relevant pairs (from HelpSteer-class or your policy).
- **Capability collapse:** narrow SFT/DPO → loses math/code/general. Fix: replay buffer (5–25% general data in every stage), capability spot-checks every eval.
- **Data safety:** PII-scrub train (Ch.03), never train on secrets/keys (they WILL leak at inference — memorization is real), filter prompt-injection-shaped data unless adversarially training FOR it (then label + isolate).
- **Deployment safety:** system-prompt + constrained decoding + output filters are RUNTIME layers — alignment doesn't replace them. Red-team the served artifact (fused+quant, not just the adapter).

---

## 7.7 Chapter 07 checklist

- [ ] SFT anchor exists + evaluated before any preference step (or ORPO justified).
- [ ] Algorithm chosen by flowchart (data format), not fashion.
- [ ] β swept downward; KTO-paired tried; 1 epoch first.
- [ ] 4-layer eval built + frozen; decontam report kept.
- [ ] Refusal-rate + capability spot-checks in every eval; replay armed.
- [ ] Every artifact hop re-evaluated; model card written.

*Next: Chapter 08 — dos and don'ts + community wisdom (the silent-bug field guide).*
