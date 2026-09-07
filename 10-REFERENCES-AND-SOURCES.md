# Chapter 10 — References & Sources (the Audit Trail)
> **Every substantive source used, with URL + date + grade + contribution.** Grades: **A** multi-source confirmed · **B** single strong · **C** anecdote (verify locally) · **H** marketing (skepticism) · **P** primary (official docs/paper/repo — graded A/B on content, P marks provenance).

---

## P. Primary sources (official docs / papers / repos) — trust-first, verify-anyway

| # | Source | URL | Date/verified | Grade | Contributed |
|---|--------|-----|---------------|-------|-------------|
| P1 | ml-explore/mlx-lm (GitHub) | https://github.com/ml-explore/mlx-lm | fetched 2026-09-07 (6.9k★, commit hours old, MLX 0.32.2) | A | Mac stack passes maintenance bar; CLI surface (lora/convert/fuse/server) |
| P2 | Unsloth LoRA Hyperparameters Guide | https://docs.unsloth.ai/get-started/fine-tuning-guide/lora-hyperparameters-guide | fetched 2026-09-07 | A | Ch.04 backbone: LR/epochs/rank/alpha/batch/grad-accum/dropout/targets/verify |
| P3 | Modal DoppelBot example | https://modal.com/docs/examples/llm-finetuning | fetched 2026-09-07 | A | Modal+torchtune+vLLM-LoRA-serve pattern; small-data overfit honesty |
| P4 | Modal hp_sweep_gpt example | https://modal.com/docs/examples/hp_sweep_gpt | via search 2026-09-07 | A/B | SLM-scratch-on-A10G ~15min/<$1; sweep+early-stop pattern |
| P5 | Modal blogs (fine-tuning-2025, llm-fine-tuning-overview) | https://modal.com/blog/fine-tuning-llms etc. | 01-2025+ | A (claims) | Axolotl/Unsloth/TorchTune positioning; LoRA+DeepSpeed template; ≤8 GPUs |
| P6 | Axolotl README + releases | https://github.com/axolotl-ai-cloud/axolotl | 2026 (v0.16–0.18) | A | ND-parallelism, FP8, async-GRPO, FSDP2/DeepSpeed, model coverage |
| P7 | Unsloth Qwen3 docs (+qwen.readthedocs) | https://docs.unsloth.ai/models/qwen3-how-to-run-and-fine-tune | 2025–26 | B | Qwen3+GRPO notebooks, 75/25 mix, MoE, RLHF suite |
| P8 | HF Preference-Tuning blog (DPO/IPO/KTO sweep) | https://huggingface.co/blog/pref-tuning | 01-2024 | A | β sweep 0.01–0.9, best 0.01; KTO-paired ≥DPO — Ch.07 β doctrine |
| P9 | Tulu-3 HF dataset cards | https://huggingface.co/datasets/allenai/tulu-3-sft-prompts-ultrafeedback (+cleaned-on-policy-70b) | 2025 | A | 267k/41.6k pinned preference recipe; ODC-BY; cleaning protocol |
| P10 | mlx-optiq docs (finetune) | https://mlx-optiq.com/docs/finetune | 2026 | B | Mac SFT→DPO two-stage, fused-CE/DPO, NEFTune, per-layer rank |
| P11 | arxiv 2511.05502 (MLX/MLC/Ollama/MPS comparison) | https://arxiv.org/pdf/2511.05502 | late-2025 | A- | MPS-not-viable, ~4GB cap corroboration; MLX-vs-MLC long-ctx split |
| P12 | arxiv 2502.10361 (multilingual HQ filtering) | https://arxiv.org/html/2502.10361 | 02-2025 | A/B | FineWeb-2 HQ @15% tokens ≈ baseline; FineWeb2-HQ |
| P13 | arxiv 2502.14709 (Group-MATES) | https://arxiv.org/html/2502.14709v1 | 02-2025 | A/B | Group-level influence; DCLM>baselines; edu-filter overfit caveat |
| P14 | arxiv 2605.12715 (mixture scaling under constraints) | https://arxiv.org/html/2605.12715 | 05-2026 | A/B | Broad-filters>repetition; ≤10% domain @26M pools |
| P15 | arxiv 2411.04257 (dedup at scale) | https://arxiv.org/html/2411.04257v1 | 11-2024 | A | MinHashLSH-F1 vs LSHBloom-54×; paragraph-level poor |
| P16 | arxiv 2511.10985 (preference curation, ICLR-2026) | https://arxiv.org/pdf/2511.10985 | 11-2025 | A/B | Hard/medium dominance; DPO-on-SFT protocol; annotated mixes |
| P17 | MMLU-CF (ACL 2025, Microsoft) | https://aclanthology.org/2025.acl-long.656.pdf | 2025 | A | 20k fresh/14 fields; scores+RANKINGS changed — contamination proof |
| P18 | mlabonne/llm-course (GitHub) | https://github.com/mlabonne/llm-course | 2023– (living) | B | SFT/distributed/monitoring doctrine corroboration |
| P19 | Soup (GitHub) | https://github.com/MakazhanAlpamys/Soup | 09-06-2026 | C+/B | Silent-bug trinity; YAML-everything; layer-streaming claim (verify) |
| P20 | semhash (minish.ai) | https://minish.ai/blog/2025-01-12-semhash-blogpost/ | 01-2025 | B | Embedding dedup + train/test decontam + multi-column — SFT-scale tool |
| P21 | Chinchilla lineage (Hoffmann et al. + Besiroglu-2024 repl.) | via emergentmind/mbrenndoerfer summaries | 2022–25 | A | D/N≈20, C≈6ND, MFU 30–60%, LR∝1/size, warmup 0.5–1% |
| P22 | NVIDIA RTX AI Garage (Unsloth beginner guide) | https://blogs.nvidia.com/blog/rtx-ai-garage-fine-tuning-unsloth-dgx-spark/ | via X 2026 | B-existence | Vendor-validated beginner on-ramp |
| P23 | torchtune docs (Llama3 tutorial, 0.3–0.6) | https://meta-pytorch.org/torchtune/stable/tutorials/llama3.html | 2025–26 | A | Exact `tune run` recipes; LoRA ~18.5GB / QLoRA <10GB peaks; distributed cmd |
| P24 | Modal Preemption + Long-Training + Volumes docs | https://modal.com/docs/guide/preemption + /examples/long-training | 2026 | A | Retries(0s,10×), 24h timeout, interrupt+grace, commit/reload mantra |
| P25 | ADEPT (ICLR 2026) + CPT survey (emergentmind 01-2026) | https://arxiv.org/html/2510.10071v1 | 2025–26 | A/B | Replay 5–30% kills forgetting; LoRA/subset updates; selective-expansion frontier |
| P26 | Magpie (ICLR 2025) | https://proceedings.iclr.cc/paper_files/paper/2025/file/be06e3802e9411381feece79b4d960c1-Paper-Conference.pdf | 2025 | A | Pre-query self-synthesis 4M; filtered-subset BEATS official Instruct |
| P27 | Vocab-expansion papers (2512.03989, 2509.26124, ICLR-25) | https://arxiv.org/abs/2509.26124 etc. | 2025 | A/B | Continued-BPE > naive; −20% seq len; finetuning-free maps |

## S. Secondary sources (guides / benchmarks / comparisons)

| # | Source | URL | Date | Grade | Contributed |
|---|--------|-----|------|-------|-------------|
| S1 | codersera Apple Silicon LLMs 2026 | https://codersera.com/blog/apple-silicon-llms-complete-guide-2026/ | 05-31-2026 | A-tiers/B-numbers | RAM-ceiling + fine-tune footprint tables; Mistral-7B/90-min datapoint |
| S2 | digitalapplied MLX 2026 guide | https://www.digitalapplied.com/blog/apple-mlx-framework-local-ai-developers-2026-guide | 06-29-2026 | B | MLX-vs-MPS-vs-cpp table; memory-math; capacity-not-speed heuristic |
| S3 | buildmvpfast MLX stack 2026 | https://www.buildmvpfast.com/blog/mlx-apple-silicon-ai-development-mac-fine-tune-llm-2026 | 03-29-2026 | B/C | Tier table; 4090-2–3× claim (C); 4,255 mlx-community models (B) |
| S4 | insiderllm MLX LoRA/QLoRA | https://insiderllm.com/guides/fine-tuning-mac-lora-mlx/ | 02-26-2026 | B | Most-actionable MLX flag bible + OOM ladder + Mac-vs-NVIDIA table |
| S5 | saketkmr MLX nutrition-LLM P2 | https://www.saketkmr.com/blog/nutrition_llm_finetune_part2 | 2025 | B | Canonical mlx_lm.lora command annotated; fuse+generate flow |
| S6 | gitconnected MLX comprehensive | https://levelup.gitconnected.com/fine-tuning-llms-locally-using-mlx-lm-a-comprehensive-guide-6049fd3014bb | 07-2025 | B | High/low-mem configs; sequential domain adaptation; stability diagnostics |
| S7 | AI Engineering Academy (Axolotl-on-Modal) | https://aiengineering.academy/LLM/ServerLessFinetuning/FinetuneLlamaAxolotlGPUModalTutorial/ | 10-13-2025 | A-pattern/B-$ | 4-stage multi-GPU Modal architecture + accelerate code |
| S8 | marktechpost framework comparison | https://www.marktechpost.com/2026/07/22/unsloth-vs-axolotl-vs-trl-vs-llama-factory-a-fine-tuning-framework-comparison-on-speed-vram-and-multi-gpu/ | 07-22-2026 | A-rank/B-num | Mechanism-level Unsloth/Axolotl/TRL/LF; breakage table — Ch.02 backbone |
| S9 | codersera fine-tuning 2026 | https://codersera.com/blog/fine-tuning-llms-complete-guide-2026/ | 05-27-2026 | B | Framework right/wrong-when; Unsloth MoE-7–12× (H) |
| S10 | checkthat.ai tools 2026 | https://checkthat.ai/answers/what-are-the-best-fine-tuning-tools | 05-14-2026 | B/C | VRAM table (5/12–20/16/7.4GB); managed-API $ context |
| S11 | spheron framework comparison | https://www.spheron.network/blog/axolotl-vs-unsloth-vs-torchtune/ | 03-05-2026 | B | 5.8h-vs-3.2h, 20B-on-4090-8h, 70B 4.2-vs-6.1h numbers |
| S12 | spheron DPO-vs-PPO | https://www.spheron.network/blog/dpo-vs-ppo-rlhf-algorithm-production-llm-alignment/ | 06-07-2026 | B | DPO-stability, ORPO/KTO/GRPO placement, decision flowchart |
| S13 | decodethefuture RLHF 2026 | https://decodethefuture.org/en/rlhf-explained/ | 08-29-2026 | B | Method×models-in-mem table; data volumes; SFT→DPO→GRPO stack |
| S14 | futureagi fine-tuning 2026 | https://futureagi.com/blog/llm-fine-tuning-guide-2025/ | 05-14-2026 | B | Goal→method table; QLoRA+DPO+eval minimal recipe |
| S15 | gopikrishnatummala post-training playbook | http://gopikrishnatummala.com/posts/mlops/modern-post-training-peft-2026/ | 04-02-2026 | B | SFT→PEFT→DPO/GRPO→merge; β tradeoff; forgetting triad |
| S16 | slavadubrov fine-tuning guide | https://slavadub.github.io/blog/2026/01/04/llm-fine-tuning-guide/ | 01-04-2026 | B+ | Memory math; LoRA-vs-QLoRA-vs-DoRA-vs-full rules; baseline-first mantra |
| S17 | elysiate PEFT 2025 | https://www.elysiate.com/blog/llm-fine-tuning-complete-guide-lora-qlora-2025 | 2025 | B | Method table (params/mem/speed/perf/use-case) |
| S18 | meta-intelligence LoRA/QLoRA/DoRA | https://www.meta-intelligence.tech/en/insight-lora-finetuning | 2025 | B (H-speed) | DoRA ≥LoRA; Unsloth-2×/60% (H); 500–1k min / 100-great wisdom |
| S19 | effloow LoRA/QLoRA 2026 | https://effloow.com/articles/llm-fine-tuning-lora-qlora-guide-2026 | 06-17-2026 | B | QLoRA-tradeoff-not-universal; 16-bit-when-fits; r16α16 starter |
| S20 | tabers77 test-driven blueprint | https://medium.com/@tabers77/llm-fine-tuning-in-2025-a-hands-on-test-driven-blueprint-dd1c7887bb99 | 08-13-2025 | B | SFT→DPO/ORPO TRL/PEFT; template/leakage/overfit; 2-evening plan |
| S21 | sivaro anti-overfit guide | https://sivaro.in/articles/fine-tune-llms-without-overfitting-a-practitioners-guide/ | 07-21-2026 | C+ | 500-deduped, wd-adapters, canary-1.5×, cosine-cooldown, task-metrics |
| S22 | teodoracoach chat-template | https://teodoracoach.substack.com/p/your-fine-tune-isnt-broken-you-skipped | 05-18-2026 | B | Template-as-contract; small-model collapse; version drift |
| S23 | spyderproxy datasets 2026 | https://spyderproxy.com/blog/best-llm-training-datasets | 05-18-2026 | A-cat/B-law | Default stack; license guide; EU/US notes; Tulu+UltraFeedback standard |
| S24 | rohan-paul Dolma/DCLM curation | https://www.rohan-paul.com/p/curating-public-datasets-for-llm | 04-20-2025 | B | 200TB→11TB; trafilatura; PII; Dolma-Toolkit; DCLM-240B |
| S25 | pebblous.ai contamination | https://blog.pebblous.ai/blog/llm-benchmark-contamination/en/ | 06-2026 | B | 29%/46%/92% + 13pp-drop + ITD-22.9% (aggregates JHU+) |
| S26 | engineersofai benchmarks | https://engineersofai.com/docs/llms/llm-evaluation/benchmarks-mmlu-humaneval-helm | 2026 | B | MMLU/HumanEval progressions; HumanEval-vs-SWE-Bench gap |
| S27 | scalastic Apple-vs-CUDA 2025 | https://scalastic.io/en/apple-silicon-vs-nvidia-cuda-ai-2025/ | 08-12-2025 | B | 75%-usable-RAM derate; CUDA-only stack gaps; MPS/M LX/CoreML table |
| S28 | branch8 MLX inference optimization | https://branch8.com/posts/apple-silicon-mlx-llm-inference-optimization-tutorial | 04-30-2026 | B | 4-bit + speculative + KV-cap + server; 97.3%-MMLU bench (B); Monday-baseline rule |
| S29 | blakecrosley MLX-on-device | https://blakecrosley.com/blog/mlx-on-device-ml-apple-silicon | 07-07-2026 | B | LoRA-adapter-ship pattern; Foundation-vs-MLX-vs-cloud decision; CoreML caveat |
| S30 | clore.ai + jenova.ai + theaiengineer (LF comparisons) | see §T-gapfill | 04–08-2026 | B | 100+ templates, Day0/Day1 tiers, Unsloth-backend −6%, SFT→DPO stage split, 2026 convergence |
| S31 | marketingscoop Modal Volumes explainer | https://www.marketingscoop.com/ai/modal-volumes-shared-persistent-storage-for-ai-and-data-pipelines/ | 05-07-2026 | B | commit/reload mantra, busy-Volume, write-once-read-many, reentrancy checklist |

## T. Tacit sources (X / Reddit / forums — Grade C unless noted)

| # | Source | URL | Date | Grade | Contributed |
|---|--------|-----|------|-------|-------------|
| T1 | @UnslothAI LoRA-hyperparams guide post (25K views) | https://x.com/UnslothAI/status/1937521408344752272 | 06-24-2025 | C-pointer (doc = A) | Pointer to P2; community reach signal |
| T2 | @akshay_pachaar RunPod+Unsloth+SGLang loop | https://x.com/akshay_pachaar/status/2020762130958647801 | 02-2026 | C | gpt-oss-20B+LoRA-on-4090 production corroboration |
| T3 | @UnslothAI NVIDIA-guide post | https://x.com/UnslothAI/status/2003098731852488864 | 2026 | C/B-exist | Pointer to P22 |
| T4 | Reddit r/LocalLLaMA MLX→GGUF→Ollama | https://www.reddit.com/r/LocalLLaMA/comments/1avu4wy/ | 02-2024 | B-pattern | Export chain + `--vocab-type hfft` gotcha (re-confirmed 2025–26) |
| T5 | jocheojeda one-file-model (Ollama/LM Studio) | https://www.jocheojeda.com/2026/08/22/one-file-model-ollama-lmstudio/ | 08-22-2026 | B | Freshest export chain; blob-extract + Q4_K_M one-screen script |
| T6 | medium Llama-3-MLX-Ollama (soumyajit) | https://medium.com/@soumyajit.swain/fine-tuning-llama-3-on-macos-with-mlx-for-ollama-deployment-6a1c0c8ddb1b | 06-2025 | B | fuse --de-quantize + convert_hf_to_gguf + Modelfile flow |
| T7 | altsoph chat-template critique | https://altsoph.substack.com/p/whats-wrong-with-chat-templates-format | 02-2026 | C | Jinja-hell + role-semantics cautions (opinionated) |
| T8 | medium birla LoRA-vs-QLoRA showdown | https://medium.com/@birla2006/llm-fine-tuning-showdown-full-fine-tuning-vs-lora-vs-qlora-which-method-should-you-choose-b876c76ab86e | 12-2025 | C | Mistral-7B micro-bench (QLoRA 94.48 ≈ LoRA 93.79, 17% util) — efficiency narrative only |

## Conflicts recorded (not hidden)

1. **Modal H100 $/hr:** $10.00 (buildmvpfast 02-2026) vs $3.95 (3 sources 07–08-2026) — prefer recent + live-check; likely SKU/region/date drift. Ch.01/09 carry the ladder + formula.
2. **4×A100-80GB $/hr:** ~$14 (AI Eng. Academy 10-2025) vs ~$10 (ladder math 2026) — same handling.
3. **Unsloth multi-GPU:** OSS-single-only (most 2025–26 sources) vs "single and multi-GPU support" (qwen.readthedocs) — Pro/expanded support in flux; verify live before planning multi-GPU Unsloth.
4. **FSDP-vs-DeepSpeed (Axolotl):** older notes prefer DeepSpeed (stability); current releases foreground FSDP2 — check Axolotl guidance at train time.
5. **Mac-vs-CUDA speed factor:** 2–3× vs 2–4× vs 3× (ResNet-50, dated) — reported as RANGE everywhere; your benchmark decides.

## Gaps (honest incompleteness)

- **X/Twitter recall was thin** (search-API limits) — mitigated via fetched primaries the posts point to + Reddit/forum supplements; all X claims graded C. (Dead-end #2, RESEARCH-LOG.)
- **`gh search` returned empty in-sandbox** — mitigated via direct fetches (mlx-lm live) + README/releases via web_search. (Dead-end #1.)
- **TorchTune/LLaMA-Factory/tokenizer-expansion/Magpie/DAPT-replay** were B-level in v1 — deepened in gap-fill pass (P23–P27, S30–S31, Ch.02 §2.3–2.4, Ch.03 §3.7, Ch.06 §6.8.1).
- **Live-checks required at train time:** Modal pricing/regions, Unsloth model-matrix + Pro terms, Axolotl latest release, mlx-community availability, dataset/model licenses.

## How to cite this corpus

> Llm-training- research corpus, `arena/01a07c14-llm-training`, 2026-09-07. Chapters 00–10 + configs. Claim grades A/B/C/H/P inline; conflicts + gaps above. Verify live-checks before spending.