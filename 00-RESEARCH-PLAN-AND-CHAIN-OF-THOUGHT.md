# PhD-Level Research: How Best to Train an LLM on Apple Silicon or on Modal
## 00 — Research Plan, Meta-Approach & Chain-of-Thought Contract

> **Status:** Living document. Updated throughout the research.
> **Date started:** 2026-09-07 (UTC)
> **Branch:** `arena/01a07c14-llm-training`
> ** Mandate from user:** PhD-level, as extensive as possible; cover methods that work *for sure*, methodology, dataset types + curation; search entire web, GitHub repos, X/Twitter; first research *what approach to take*, then proceed; **document every aspect of chain-of-thought and everything useful — non-negotiable**; proceed cautiously and meticulously.

---

## 0. How I interpreted the task

The user wants **not** a shallow "how to fine-tune" blog post, but a **research-grade training manual** that answers:

1. **What is actually feasible** on (a) Apple Silicon (MacBook / Mac Studio / Ultra, MLX + unified memory) and (b) Modal (serverless NVIDIA GPUs, per-second billing)?
2. **Which methods work for sure** — i.e., battle-tested, reproducible, with named frameworks, versions, configs — vs. which are experimental / hype?
3. **Full methodology** — end-to-end pipeline from problem definition → data → tokenization → training → alignment → evaluation → deployment, with decision points.
4. **Training dataset types + curation** — what data for pretrain vs. SFT vs. preference/alignment, where to get it, how to clean/filter/dedup/decontaminate/mix, licensing, and how to build custom domain data.
5. **Community wisdom** — what practitioners on GitHub, X/Twitter, Reddit, HF forums actually report: dos and don'ts, failure modes, cost traps, silent bugs (loss masking, chat templates, packing, LR, etc.).

### Scope decisions (my reasoning — Chain-of-Thought #1)

- **"Train an LLM" is ambiguous.** It spans 4 distinct regimes with 1000x different cost/compute:
  - (R1) **Pretrain from scratch** (random init → base model). Only realistic at small scale (10M–1B params) on these platforms; 7B+ pretraining is effectively out of reach on a Mac and very expensive on Modal.
  - (R2) **Continued pretraining / domain-adaptive pretraining (DAPT)** on unlabeled domain text. Feasible for 1–8B models on both platforms with care.
  - (R3) **Supervised fine-tuning (SFT) / instruction tuning** — the sweet spot for both platforms.
  - (R4) **Preference alignment** (DPO/ORPO/KTO/RLHF/GRPO) after SFT. Feasible, with caveats.
- I will **not** pretend full 70B pretraining is feasible on a MacBook. Intellectual honesty is part of "works for sure." I will give a **feasibility matrix** with memory math and cost math so the reader can self-place.
- **Apple Silicon** = MLX / mlx-lm (+ PyTorch MPS as a fallback, llama.cpp for inference, MLX-VLM for multimodal). Key constraint: unified memory capacity vs. slower-than-CUDA throughput; no multi-GPU (except experimental Thunderbolt clustering); 4-bit QLoRA is the enabler.
- **Modal** = serverless CUDA (T4/L4/A10/A100/H100/H200/B200). Key advantages: per-second billing, up to 8 GPUs/function, easy sweeps, Volumes for checkpoints; key traps: preemption, cold starts, region multipliers, storage/egress, timeout limits.
- I will treat **Unsloth, Axolotl, TRL+PEFT, TorchTune, LLaMA-Factory, MLX-LM, mlx-optiq** as the framework shortlist because they recur across every source, and compare them on speed/VRAM/multi-GPU/model-coverage/learning-curve axes.

### What "works for sure" means (Chain-of-Thought #2)

I define a method as "works for sure" iff:
1. It has **≥2 independent reproductions** (official docs + community tutorial + benchmark, or paper + implementation + third-party eval).
2. There is a **pinned, runnable recipe** (command or YAML or notebook) — not just prose.
3. Failure modes and resource requirements are **quantified** (VRAM/RAM, time, cost), not hand-waved.
4. It is **maintained in 2025–2026** (last commit/docs update recent; supports current model families: Llama 3.x, Qwen 2.5/3.x, Mistral, Gemma 3/4, Phi-4).

Anything else goes in "promising / experimental / use with caution."

---

## 1. Research approach (the "research on what approach to take" — as requested)

### 1.1 Research questions (RQs)

| ID | Question | Why it matters |
|----|----------|----------------|
| RQ1 | What can each platform physically do (memory/compute/envelope)? | Prevents impossible plans; grounds all recommendations |
| RQ2 | Which training regimes (R1–R4) map to which platform + budget? | The core decision the reader must make |
| RQ3 | Which frameworks/methods are battle-tested per regime in 2025–26? | "Works for sure" shortlist |
| RQ4 | What datasets (pretrain/SFT/preference) are SOTA-open, and what are their licenses/sizes/quality? | Data is >50% of outcome |
| RQ5 | What is the SOTA curation pipeline (extract→clean→filter→dedup→PII→tox→decontaminate→mix→tokenize)? | Reproducible data quality |
| RQ6 | What hyperparameters + configs actually work (LR, rank, epochs, packing, masking, chat template)? | Where most fine-tunes silently fail |
| RQ7 | How to evaluate (benchmarks, held-out, LLM-judge, human) and when to stop? | Prevents overfit theater |
| RQ8 | What do practitioners report as dos/don'ts, silent bugs, cost traps? | Tacit knowledge not in papers |
| RQ9 | What does it cost (time × $) per regime/platform/GPU? | Budgeting; Modal vs. Mac decision |
| RQ10 | What is the minimal reproducible "hello-train" on each platform? | Reader can verify in <1 hr / <$5 |

### 1.2 Source strategy (triangulation)

For each claim I seek **3 legs**:
1. **Primary:** official docs / papers / model & dataset cards (MLX, Modal, HF, arXiv).
2. **Secondary:** reputable guides/benchmarks (Modal blog, HuggingFace blog, MarkTechPost benchmarks, AI Engineering Academy, framework docs).
3. **Tertiary / tacit:** GitHub repos/issues, X/Twitter threads, Reddit, HF forums — for failure modes and "actually works" confirmation.

Search coverage plan:
- [x] Web: Apple Silicon MLX fine-tuning, memory ceilings, QLoRA on Mac
- [x] Web: Modal fine-tuning tutorials, multi-GPU Axolotl on Modal
- [x] Web: LoRA/QLoRA/DoRA comparison 2025–26
- [x] Web: Framework comparison (Unsloth/Axolotl/TRL/TorchTune/LLaMA-Factory)
- [x] Web: Modal GPU pricing 2026
- [x] Web: Pretraining datasets (FineWeb, Dolma, RedPajama) + curation
- [x] Web: SLM from scratch (nanoGPT, TinyStories)
- [ ] Web: DPO/ORPO/RLHF/GRPO alignment recipes
- [ ] Web: Tokenization, data mixing, Chinchilla scaling, DCLM/DataComp
- [ ] Web: MLX vs PyTorch-MPS limits, llama.cpp/GGUF export
- [ ] Web: Evaluation (MMLU, HumanEval, IFEval, held-out, decontamination)
- [ ] Web/X: practitioner dos & don'ts, silent bugs (loss masking, chat template, packing)
- [ ] GitHub: top repos (mlx-lm, axolotl, unsloth, torchtune, llamafactory, trl, mlx-optiq, Modal examples)
- [ ] X/Twitter: site:x.com threads on MLX training, Unsloth tips, Modal training
- [ ] Fetch: key primary pages (Modal docs/examples, MLX-LM GitHub, Axolotl GitHub, Unsloth docs, FineWeb/Dolma papers)

### 1.3 Evidence grading

Every substantive claim gets a grade in the notes:
- **A** — primary source + independent reproduction (docs + benchmark or 2+ tutorials with numbers).
- **B** — single strong source (official docs or well-evidenced guide) but thin independent confirmation.
- **C** — community anecdote / single thread; plausible, needs local verification. Marked "verify locally."
- **H** — hype/marketing claim (e.g., "10x faster") without reproducible benchmark. Quoted with skepticism.

### 1.4 Output structure (this repo)

| File | Content |
|------|---------|
| `00-RESEARCH-PLAN-AND-CHAIN-OF-THOUGHT.md` | This file: plan + reasoning contract |
| `RESEARCH-LOG.md` | Timestamped chain-of-thought + everything useful found, in order |
| `01-LANDSCAPE-AND-FEASIBILITY.md` | Platform envelopes, feasibility matrix, memory/cost math |
| `02-METHODS-THAT-WORK-FOR-SURE.md` | Battle-tested stacks per regime with runnable recipes |
| `03-DATASETS-AND-DATA-CURATION.md` | Dataset catalogue + curation pipeline + licensing |
| `04-TRAINING-METHODOLOGY-STEP-BY-STEP.md` | End-to-end methodology, hyperparameters, failure taxonomy |
| `05-APPLE-SILICON-PLAYBOOK.md` | Mac-specific playbook (MLX-LM, QLoRA, memory tricks, export) |
| `06-MODAL-PLAYBOOK.md` | Modal-specific playbook (GPUs, Volumes, Axolotl/Unsloth, sweeps, cost control) |
| `07-EVALUATION-ALIGNMENT-SAFETY.md` | Alignment (SFT→DPO/ORPO/GRPO) + eval + safety/decontamination |
| `08-DOS-AND-DONTS-COMMUNITY-WISDOM.md` | Practitioner wisdom, silent bugs, cost traps |
| `09-COSTS-AND-DECISION-MATRIX.md` | Cost models + decision trees + minimal hello-trains |
| `10-REFERENCES-AND-SOURCES.md` | Every source with URL, grade, and what it contributed |
| `configs/` | Runnable starter configs (MLX-LM cmd, Axolotl YAML, Unsloth script, Modal app stub, data schema) |
| `README.md` | Index + how to read this research |

### 1.5 Quality bar / anti-shortcuts

- No recommendation without **resource math** (GB, hours, $) or a pointer to where to compute it.
- No dataset without **license + size + quality notes + when to use/when to avoid**.
- No framework claim without **version-pinned pointer** (repo + doc page) and stated limits (e.g., "Unsloth OSS = single-GPU").
- All X/Twitter/community claims labeled with grade **C** unless corroborated.
- Where sources conflict (e.g., Modal H100 $/hr varies by page/region), I record **all values + date + caveat** rather than picking one silently.

---

## 2. Chain-of-thought ledger (high-level; details in RESEARCH-LOG.md)

| # | Reasoning step | Conclusion |
|---|----------------|------------|
| CoT-1 | Disambiguated "train an LLM" into R1–R4 regimes | Must give per-regime feasibility, not one-size advice |
| CoT-2 | Defined "works for sure" as 4-criterion bar | Filters hype; structures Ch.2 |
| CoT-3 | Chose triangulation (primary/secondary/tacit) + evidence grades A/B/C/H | Every claim traceable; community wisdom kept but labeled |
| CoT-4 | (next) Establish platform envelopes first (RQ1) before recommending methods | Memory/cost math grounds everything else |
| CoT-5 | (next) Shortlist frameworks by recurrency + maintenance + limits | Unsloth/Axolotl/TRL/TorchTune/LLaMA-Factory/MLX-LM |
| CoT-6 | (next) Build dataset catalogue by stage (pretrain/SFT/preference) + curation pipeline | Data chapters are the longest; license table is mandatory |
| CoT-7 | (next) Extract hyperparameters + silent bugs from ≥3 sources each | Loss masking, chat templates, packing, LR/rank/epochs |
| CoT-8 | (next) Cost-model Modal per-second billing + Mac amortization | Decision matrix + hello-trains |

---

## 3. Risks & mitigations (research on the approach, continued)

| Risk | Mitigation |
|------|------------|
| Web sources stale (2023–24) in a fast field | Prefer 2025–26 pages; record page dates; cross-check framework docs |
| Marketing numbers ("2–5x faster") taken as fact | Grade H; require independent benchmark; report ranges not points |
| X/Twitter hard to search reliably | Use site:x.com queries + secondary summaries; grade C; never sole basis |
| Modal pricing varies by region/GPU sku/date | Record every quote with source+date; give formula, not just number |
| Apple Silicon advice varies wildly by RAM tier | Always tier advice by 8/16/32/64/96–128GB; give memory math |
| Pretraining-from-scratch expectations unrealistic | State Chinchilla math upfront; redirect to SLM-scale or fine-tune |

---

*Next: see `RESEARCH-LOG.md` for the timestamped, step-by-step thought + findings trail, and Chapters 01–10 for synthesized results.*
