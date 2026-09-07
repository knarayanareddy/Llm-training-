# How Best to Train an LLM on Apple Silicon or on Modal — PhD-Level Research Corpus

**An extensive, evidence-graded research manual: methods that work *for sure*, full methodology, dataset types + curation, community wisdom, costs, and runnable starters — for training on a Mac (MLX) or on Modal (serverless CUDA).**

> Every claim is graded: **A** multi-source confirmed · **B** single strong source · **C** community anecdote (verify locally) · **H** marketing/hype (skepticism) · **P** primary (official docs/papers/repos). Conflicts are recorded, not hidden. Chain-of-thought is fully logged (non-negotiable mandate) in `00-…` + `RESEARCH-LOG.md`.

## Start here (5-minute path)

1. **`01-LANDSCAPE-AND-FEASIBILITY.md`** — what each platform can actually do (regimes R1–R4, memory math, Chinchilla math, base-model selection). **Read first.**
2. **`09-COSTS-AND-DECISION-MATRIX.md`** — platform/framework/GPU flowcharts + hello-trains (<1 hr / <$5).
3. **`04-TRAINING-METHODOLOGY-STEP-BY-STEP.md`** — the 10-step pipeline (baseline → eval-first → smoke → train → align → artifact).
4. Your platform playbook: **`05-APPLE-SILICON-PLAYBOOK.md`** (Mac) or **`06-MODAL-PLAYBOOK.md`** (Modal).
5. **`08-DOS-AND-DONTS-COMMUNITY-WISDOM.md`** — the 12 silent killers + pre-flight card. Tape it to your monitor.

## Full index

| File | Content |
|------|---------|
| `00-RESEARCH-PLAN-AND-CHAIN-OF-THOUGHT.md` | Research plan: RQs, source strategy, evidence grades, output structure, CoT ledger |
| `RESEARCH-LOG.md` | Timestamped chain-of-thought + everything useful found, in order (the audit trail) |
| `01-LANDSCAPE-AND-FEASIBILITY.md` | Regimes R1–R4, Mac envelope (tiers/derate), Modal envelope (GPUs/billing), Chinchilla physics, base-model selection |
| `02-METHODS-THAT-WORK-FOR-SURE.md` | Battle-tested stacks: MLX-LM, Unsloth, Axolotl, TorchTune, LLaMA-Factory, TRL, mlx-optiq, R1/R2 paths, quarantine list |
| `03-DATASETS-AND-DATA-CURATION.md` | Data-regime map, pretrain/SFT/preference catalogues, license traffic light, 11-stage curation pipeline, tools, volumes |
| `04-TRAINING-METHODOLOGY-STEP-BY-STEP.md` | 10-step methodology, hyperparameter doctrine (SFT/DPO/pretrain), monitoring table, iteration protocol |
| `05-APPLE-SILICON-PLAYBOOK.md` | Mac tiers, setup, canonical SFT run, OOM ladder, DPO, long-ctx, export chain, off-ramps |
| `06-MODAL-PLAYBOOK.md` | Modal mental model, Unsloth/Axolotl/TorchTune paths, Volumes, sweeps, failure playbook, bill hygiene |
| `07-EVALUATION-ALIGNMENT-SAFETY.md` | SFT→DPO/GRPO stack, algorithm flowchart, DPO protocol + β doctrine, 4-layer eval, contamination, safety |
| `08-DOS-AND-DONTS-COMMUNITY-WISDOM.md` | 12 silent killers (with detections), dos/don'ts, attributed community voices, pre-flight card |
| `09-COSTS-AND-DECISION-MATRIX.md` | Cost formulas, worked $ examples, 4 decision matrices, 4 hello-trains, budget templates |
| `10-REFERENCES-AND-SOURCES.md` | All 50+ sources: URL + date + grade + contribution; conflicts + gaps |
| `configs/` | Runnable starters: Axolotl YAML, Modal+Unsloth script, Mac MLX script, data-schema examples |

## The one-paragraph answer

**R3 SFT with LoRA/QLoRA is the move for almost everyone**: on your Mac via **MLX-LM** if the model fits ~75% of unified RAM (7–8B QLoRA on 16GB; 14B on 32GB; 30B on 64GB), else on Modal via **Unsloth** (1 GPU, fastest) or **Axolotl** (multi-GPU/prod). Then **R4 DPO** (pairs, β swept small) / KTO (binary) / GRPO (verifiable). **R2 continued pretraining** only with 100M+ domain tokens + replay. **R1 from scratch** only ≤1B (Chinchilla math kills 7B side projects). Data quality > quantity; template discipline + masking + dedup + decontamination are non-negotiable; eval frozen before train; re-eval every artifact hop. Full evidence + numbers + recipes inside.

## How to verify (don't trust — check)

- **Hello-trains** (Ch.09 §9.4): Mac-SFT 45 min/$0 · Modal-smoke 30 min/<$1 · SLM-scratch 15 min/<$1 · export-chain 30 min/$0.
- **Live-checks** (prices/versions move): Modal pricing page, Unsloth supported-model matrix + Pro terms, Axolotl latest release + FSDP-vs-DeepSpeed note, mlx-community model availability, dataset licenses.
- **Gaps** (see Ch.10 §Gaps + RESEARCH-LOG): X-thread recall was thin (graded C); TorchTune/LLaMA-Factory/tokenizer-expansion coverage is B-level — deepened in the gap-fill pass below.

*Branch: `arena/01a07c14-llm-training` · Started 2026-09-07 · See `RESEARCH-LOG.md` for the complete thought trail.*
