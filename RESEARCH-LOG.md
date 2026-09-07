# RESEARCH LOG — Timestamped Chain-of-Thought + Everything Useful Found
> **Contract:** Every reasoning step, search, source skimmed, decision, dead end, and useful snippet is logged here in order. Grades: **A**=multi-source confirmed, **B**=single strong source, **C**=community anecdote (verify locally), **H**=marketing/hype (skepticism).
> Dates in UTC. Started 2026-09-07.

---

## 2026-09-07 13:35 — T+0: Task intake & repo recon

**Thought:** User demands PhD-level, extensive, web+GitHub+X coverage, methodology + datasets + curation, Apple Silicon OR Modal, with full chain-of-thought documentation (non-negotiable), "proceed cautiously and meticulously."
**Action:** Listed repo: only `README.md` ("# Llm-training-") + `.git`, branch `arena/01a07c14-llm-training`, clean tree. So I am building the research corpus from zero.
**Decision:** Two-phase structure: (Phase 0) research *the approach* → `00-RESEARCH-PLAN...`; (Phase 1) execute searches → synthesize Chapters 01–10 + configs. Log everything here.
**Why this order:** Without RQs + evidence grades + feasibility framing first, "extensive" becomes an undifferentiated link dump. The plan is the quality control.

## 2026-09-07 13:38 — T+1: Defined regimes R1–R4 + "works for sure" bar (CoT-1, CoT-2)

**Thought:** "Train an LLM" collapses 4 regimes differing by ~1000x cost. If I don't separate them, any recommendation will mislead someone. Also "works for sure" needs an operational definition or it becomes vibes.
**Decision:** R1 pretrain-from-scratch / R2 continued pretraining / R3 SFT / R4 alignment; 4-criterion bar (≥2 reproductions, runnable recipe, quantified resources, maintained 2025–26).
**Consequence:** Feasibility matrix becomes Chapter 01; only bar-passing methods enter Chapter 02.

## 2026-09-07 13:40 — T+2: Search batch 1 launched (platform envelopes + PEFT + Modal)

**Thought:** Ground in platform constraints FIRST (RQ1) before methods. Four parallel queries: (a) Apple Silicon MLX train/fine-tune 2025–26, (b) Mac unified-memory limits MLX-LM LoRA, (c) Modal GPU fine-tune tutorials 2025, (d) LoRA/QLoRA/DoRA comparison.
**Also tried:** `gh search repos` for mlx/modal — returned empty (no auth or no matches in sandbox). **Dead end #1 logged.** Fallback: web_search for GitHub repos + direct fetch_page of known repo URLs (github.com/ml-explore/mlx-lm, axolotl-ai-cloud/axolotl, unslothai/unsloth, etc.).

### Findings batch 1 (with grades + use)

**A. Apple Silicon / MLX landscape — CONVERGENT across 4 sources (Grade A-)**
- Source: codersera Apple Silicon LLMs 2026 guide (05-31-2026): unified-RAM ceiling table (8GB→3–4B … 64GB→70B Q4 … 192GB Ultra→405B Q2). Fine-tune footprints: 7–8B QLoRA ~7–8GB (fits 16GB Mac); 13–14B ~14–18GB (needs 32GB); 32B QLoRA ~20–25GB (48GB+); 70B needs 96GB+. Real example: Mistral 7B QLoRA 5k examples ~90 min on M2 Max 32GB, peak ~7GB. **Use:** Ch.01 feasibility table + Ch.05 playbook. Note: numbers are *working memory*, plausible but treat exact tok/s as hardware-specific (Grade B for speeds, A for tier ordering).
- Source: digitalapplied MLX 2026 guide (06-29-2026): MLX vs llama.cpp vs PyTorch-MPS table — key claim PyTorch MPS has ~4GB single-tensor cap / OOM past ~2k tokens (Grade B; needs MPS doc corroboration, but consistent with known MPS limits). Memory math table: 7–8B BF16 ~14–16GB vs 4-bit ~3.5–4GB, min RAM ~8–9GB; 70B 4-bit ~35GB, min ~42–48GB. Decision heuristic: "if bottleneck is capacity not speed, MLX on well-specced Mac is cheapest viable path." **Use:** Ch.01 + Ch.05.
- Source: buildmvpfast MLX stack 2026 (03-29-2026): tier table M2/M3 Air 16GB→7B QLoRA ~6–7GB; M3 Pro 36GB→7B full LoRA ~14GB / 14B QLoRA ~9GB; M4 Max 64GB→30B QLoRA ~17GB; 128GB→70B QLoRA tight. Claims: RTX 4090 ~2–3x faster than Apple Silicon when model fits 24GB VRAM (Grade B/C — plausible, single source); mlx-community >4,255 pre-converted models (03-2026) (Grade B, checkable on HF). Sweet-spot quote: "inference, prototyping, parameter-efficient fine-tuning" for Mac; "NVIDIA ~3x on ResNet-50" for large training (Grade C/H — old-ish benchmark, don't overcite).
- Source: insiderllm MLX LoRA guide (02-26-2026): **most actionable MLX recipe so far.** Params table: --iters 1000 (300–600 enough for 200–500 ex), --batch-size 4 (↓ to 1–2 on pressure), --num-layers 16 (↓ to 8/4 to save mem), --lr 1e-5, --fine-tune-type lora/dora/full, --grad-checkpoint, --mask-prompt (recommended for chat). QLoRA = quantize first (`mlx_lm.convert -q --q-bits 4`) then `mlx_lm.lora`. Troubleshooting ladder: batch→layers→grad-checkpoint→close apps→smaller model. Mac-vs-NVIDIA table (Grade B for structure, C for exact tok/s). **Use:** Ch.02 recipe + Ch.05 playbook verbatim (with attribution).
- Source: dev.to mlx-tune piece (03-17-2026): thin/AI-slop quality, but corroborates LoRA/QLoRA-in-8GB+ claim (Grade C; use only as corroboration, not primary).
- **Synthesis thought:** MLX-LM LoRA/QLoRA/DoRA is *the* "works for sure" Apple path. MPS-PyTorch is a porting fallback with memory caps. Exact speeds vary; tier ceilings are convergent → Grade A for tiers, B for absolute numbers.

**B. Modal + multi-GPU Axolotl — strong primary-ish tutorial (Grade A-/B+)**
- Source: AI Engineering Academy — Axolotl on Modal multi-GPU (10-13-2025): full 4-stage pipeline (preprocess 1 GPU → train 4×A100-80GB → merge LoRA 1 GPU → inference) with `accelerate launch --multi_gpu` code, Modal Volumes, secrets, 24h timeout. Mentions $3.50/hr 1-GPU and $14/hr 4×A100-80GB figures (treat as **date-stamped, verify vs Modal pricing page** — Grade C for $; Grade A for architecture pattern).
- Source: Modal docs hp_sweep_gpt example: SLM-from-scratch on A10G ~15 min <$1 (Grade A for "Modal can do this pattern," C for exact $/time which depend on model size).
- Source: Modal blog llm-fine-tuning-overview + fine-tuning-llms-2025: official positioning — Modal template with LoRA+DeepSpeed, up to 8 GPUs, FSDP/DeepSpeed/accelerate; beginner→Axolotl, limited-GPU→Unsloth, PyTorch-native→TorchTune, multi-GPU→Axolotl (Grade A for Modal's own claims; still cross-check with benchmarks).
- **Synthesis thought:** Modal "works for sure" = Axolotl (multi-GPU/YAML) + Unsloth (single-GPU speed) + TRL (custom). Modal Volumes + secrets + timeout + per-second billing are the load-bearing platform facts.

**C. PEFT methods — convergent (Grade A)**
- elysiate 2025 guide: method table (Full 100% / LoRA 0.1–1% / QLoRA same-but-low-mem / DoRA 0.5–2% best quality / prefix/p-tuning). Rule: full only with unlimited compute; LoRA default; QLoRA constrained; DoRA quality-critical.
- slavadubrov 2026 guide (01-04-2026, high quality): memory math (BF16 ~2B/param bytes, 4-bit ~0.5B/param + overhead); LoRA vs QLoRA vs DoRA vs full decision rules; framework table (Unsloth speed / Axolotl declarative+distributed / TRL control / TorchTune PyTorch-native). Key mantra: baseline first, retrieval≠SFT, hold out eval, choose deployment artifact before method. **Use heavily in Ch.02/Ch.04.**
- meta-intelligence 2026 guide: DoRA (ICML'24) direction+magnitude decomposition ≥ LoRA at same rank, no inference overhead; Unsloth 2x/60% claims (Grade H until benchmarked); data guidance 500–1k min pairs, 5–10k domain, "100 great > 10k noisy" (Grade B — widely corroborated wisdom).
- effloow 2026 guide: QLoRA tradeoff is NOT a universal % — depends on quant/dataset/seq-len/targets/eval; 16-bit LoRA when VRAM allows (removes quant as error source); starter config r=16 α=16 all-linear +DoRA 2–3 epochs lr 2e-4 (Grade B; record as *a* starter, not gospel).
- medium birla 2025 showdown: Mistral-7B small experiment — Full 100% / QLoRA 94.48% / LoRA 93.79% (!), QLoRA 17% GPU util. **Thought:** single small experiment; directionally supports "QLoRA ≈ LoRA" but absolute accuracies are task-specific → Grade C; cite only for efficiency narrative + cost-framing ("only method across all GPU tiers"), not as general accuracy claim.

## 2026-09-07 13:52 — T+3: Search batch 2 (frameworks × Modal pricing × pretrain data × SLM-scratch)

**Thought:** Need (i) framework speed/VRAM/multi-GPU numbers, (ii) Modal $/hr truth (expect conflicts → record all), (iii) pretraining dataset SOTA + curation pipeline, (iv) from-scratch SLM feasibility proof.

### Findings batch 2

**D. Framework comparison — now 5 sources, convergent ranking (Grade A for ranking, B for exact numbers)**
- codersera fine-tuning 2026 (05-27-2026): Unsloth single-GPU / Axolotl multi-GPU+long-context+CI / TRL custom / MLX-LM Mac / LLaMA-Factory GUI. Notes Unsloth MoE support 02-2026 7–12x claim (Grade H) + 500+ models incl. Llama 4/Qwen 3.6/Gemma 4/DeepSeek V4/gpt-oss (Grade B — checkable).
- marktechpost 07-22-2026 (best technical comparison): mechanism-level — Unsloth=hand-written Triton kernels + manual backprop derivations, 0% accuracy degradation vs QLoRA per HF writeup; Axolotl=YAML over Transformers/PEFT/TRL/Accelerate/DeepSpeed, parallelism composability (FSDP2/DeepSpeed/TP/CP/EP via DeviceMesh); TRL=primitive layer (packing, padding-free, Liger, vLLM-sleep GRPO, Ring Attention, ALST/Ulysses); LLaMA-Factory=breadth+zero-code, thin above 1 node. Breakage table is gold: Unsloth breaks on TP/CP/EP + unsupported models; Axolotl on learning curve + divisibility constraints; TRL on defaults; LF on UI boundary. Choice rules map 1:1 to my shortlist. **Use as Ch.02 backbone.**
- checkthat.ai 2026 tools: VRAM table (7B QLoRA: Unsloth ~5GB / Axolotl ~12–20GB / LF ~16GB / TorchTune ~7.4GB) — Grade B/C (single aggregator; corroborate); cost column (Together $0.48/1M etc.) useful for Ch.09 managed-alternative context.
- spheron axolotl-vs-unsloth-vs-torchtune 03-05-2026: numbers — Unsloth 2–5x / 70% less VRAM; Axolotl 5.8h vs Unsloth 3.2h (Llama 3.1 8B QLoRA A100-40GB); 20B QLoRA on RTX 4090 in 8h w/ Unsloth; 70B QLoRA 4.2h (Unsloth) vs 6.1h (Axolotl) on big-GPU tier. Grade B (benchmark w/o full methodology shown; plausible, needs pinning). Recommendations by persona/hardware tier — useful for Ch.09.
- Modal blog 01-27-2025 (official): beginner→Axolotl / limited-GPU→Unsloth / PyTorch→TorchTune / multi-GPU→Axolotl; Unsloth 2–5x + 80% less mem vs FA2, no accuracy loss (Triton attention, no approximation). Grade A for "Modal endorses these three"; H for exact speedup (vendor-adjacent).
- **Synthesis thought:** Ranking is settled: single-GPU speed=Unsloth; multi-GPU/repro=Axolotl; control=TRL; PyTorch-native=TorchTune; zero-code/GUI=LLaMA-Factory; Mac=MLX-LM. Exact speedups stay ranges with Grade H/B labels. Unsloth OSS single-GPU-only + Pro multi-GPU is a decision-critical limit (record in Ch.02 + Ch.09).

**E. Modal pricing — CONFLICTS FOUND, all recorded (Grade B individually, A as "verify live")**
- buildmvpfast calculator 02-26-2026: A10G $1.10/hr, A100-40GB $3.73/hr, H100 $10.00/hr (!).
- costbench 07-29-2026: T4 $0.59 / L4 $0.80 / A10 $1.10 / L40S $1.95 / A100-40GB $2.10 / A100-80GB $2.50 / RTX-PRO-6000 $3.03 / H100-80GB $3.95 / H200 $4.54 / B200 $6.25 / B300 $7.10; CPU $0.047/core-hr; mem $0.008/GiB-hr; $30 starter credits; Team $250/mo + $100 credit.
- computeprices 08-26-2026: same ladder as costbench (A100-SXM $2.50, H100-SXM $3.95...) — corroborates costbench.
- spheron 07-14-2026: same base rates + **region multiplier 1.5–1.75x warning**, preemption default, cold starts seconds→60s+, ≤8 GPUs/function (4 for A10), multi-node private beta, Volumes persistent vs ephemeral local.
- **Thought:** H100 $10 vs $3.95 conflict = probably different date/region/GPU-variant (H100 PCIe vs SXM?) or stale page. Rule: Ch.09 gives the *ladder + formula + live-check instruction*, never a single $ number. Per-second billing + $30 free tier + preemption + region multiplier are the durable facts.

**F. Pretraining datasets + curation — rich haul (Grade A/B)**
- spyderproxy 05-18-2026 (best single catalogue): default stack = Common Crawl → FineWeb-Edu/Dolma-class filtering; FineWeb 15T / FineWeb-Edu 1.3T (edu classifier); code=Stack v2 900B + StarCoderData; math=OpenWebMath/FineMath; +Wiki/SE/Gutenberg; multilingual=FineWeb-2 (1000+ langs), HPLT 2.0 4.5T/75 langs, Madlad-400, OSCAR 23.01; SFT=Tulu-3-SFT-Mix 940k (AI2) + UltraFeedback 64k pairs for DPO + OpenAssistant + Magpie 1M+; decontaminate vs evals. Licensing: ODC-By/Apache-2.0/MIT/CC-BY/PD = commercial-friendly (FineWeb, RedPajama-V2, Stack v2 OSI-only, Wiki, Gutenberg); avoid CC-NC/research-only/Books3/pre-2024 LAION/news scrapes. Chinchilla ~15–30 tok/param (70B→1–2T; Llama-3.3-70B did ~15T). EU AI Act opt-out (robots/llms.txt) + training-data summary; US unsettled post-NYT-v-OpenAI. **Use as Ch.03 spine.**
- rohan-paul Dolma/DCLM piece 04-20-2025: Dolma ~200TB raw → 11TB clean (~3T tok); trafilatura/custom parsers; PII scrub (esp. code commits); 2024–25 pipeline = lang-detect + heuristic + model-quality + PII + multi-level dedup; Dolma Toolkit 2024 (download CC, filter, dedup, analyze); DataComp-LM/DCLM late-2024 (240B pool, filter-mix competition; model-filtering + mixing beats baselines; OpenLM codebase). Governance: datasheets, attribution, transparency wave. **Use in Ch.03 pipeline + tools.**
- ritvik19 FineWeb explainer: 15T tok / 44TB / 96 CC snapshots. (Short; corroborates scale.)
- arxiv 2502.10361 multilingual filtering: FineWeb-2 + Transformer/FastText classifiers → baseline parity at ~15% tokens; FineWeb2-HQ (20 langs, 10% retention). Supports "model-based filtering >> raw scale" thesis (Grade A-paper, B-generality).
- arxiv 2502.14709 Group-MATES: group-level influence > individual influence; DCLM pipeline (heuristic+dedup+model-filter) already beats C4/FineWeb/RedPajama baselines; Edu-classifier can overfit on well-curated data (wins knowledge, loses elsewhere). **Thought:** important nuance for Ch.03 — don't blindly stack "edu" filters; ablate on YOUR evals.
- **Synthesis thought:** Ch.03 structure settled: catalogue-by-stage table (pretrain/code/math/multilingual/SFT/preference) + license traffic-light + pipeline stages + tool pointers (Dolma Toolkit, DCLM/OpenLM, trafilatura, FastText) + mixing/scaling laws + "filter-can-overfit" caveat.

**G. SLM-from-scratch — feasibility confirmed at small scale (Grade B)**
- ChaitanyaK77 SLM repo + medium walkthrough + HF abhilash88 tinystories-slm-gpt: TinyStories + BPE/tiktoken + nanoGPT-style Transformer (n_layer 4, n_head 4, n_embd 128, block 128, GPT-2 vocab) trains on single GPU/CPU, ~87MB weights, "Once upon a time" generation. **Use:** Ch.01 R1 feasibility proof + Ch.09 hello-train candidate + Modal A10G <$1/15-min corroboration.

## 2026-09-07 T+4 (next): batches 3–4 — alignment (DPO/ORPO/GRPO), tokenization/mixing/scaling, MPS vs MLX limits, eval/decontamination, X/Twitter dos-don'ts, GitHub primary fetches.
*(Log continues below as searches complete.)*

## 2026-09-07 T+5: Search batch 3 (alignment, silent bugs, MPS-vs-MLX, Chinchilla)

**Thought:** Need alignment decision-tree (DPO/ORPO/KTO/GRPO/PPO), the tacit failure-mode list (templates/masking/packing), MPS limits confirmation, and scaling-law numbers for R1 feasibility math.

### Findings batch 3

**H. Alignment — decision tree now convergent across 4 sources (Grade A for structure, B for hyperparams)**
- gopikrishnatummala post-training playbook 04-02-2026: 2026 stack = SFT (10k–100k) → LoRA/DoRA → DPO-or-GRPO → optional TIES/DARE merge. β = alignment-capability knob (low=creative/capable-risky, high=safe/over-refusal). Failure triad: over-aligned refusals / under-aligned / capability collapse (fix: replay buffer + right β). (Grade B; single author but matches HF/TRL guidance.)
- futureagi 2026 guide 05-14-2026: goal→method table (style=SFT-LoRA; instruct=SFT→DPO; preference=DPO/IPO; reasoning-verifiable=GRPO; domain=CPT→SFT). Minimal recipe: QLoRA SFT in Unsloth on 1×H100 → DPO if pairs → GRPO if verifiable reward. DPO snippet (DPOTrainer, beta=0.1, 1 epoch). (Grade B.)
- spheron DPO-vs-PPO 06-07-2026: DPO=1 hyperparam that matters (β), stable, failure=low-quality/inconsistent pairs (reward margin never widens); ORPO=no ref model, single-model, lower VRAM, SFT+pref merged — good w/o strong SFT anchor; KTO=binary thumbs data; GRPO=verifiable reward. Flowchart: pairs?→(multi-turn+infra? PPO : DPO/IPO); no pairs→(binary? KTO : verifiable? GRPO : collect pairs). PPO=4 models in mem (actor/critic/ref/reward). (Grade B; use flowchart in Ch.07.)
- decodethefuture RLHF 08-29-2026: comparison table (PPO 4 models/very-high; DPO 2/low=default-2026; KTO 2/low; ORPO 1/very-low; GRPO 2/medium; DAPO 1/no-KL; CAI 4/high). Data volumes: InstructGPT ~33k pairs + ~13k demos; modern DPO ≥10k pairs, comfort 50–100k; RM training 50–500k. 2026 production stack: SFT→DPO/SimPO→GRPO/DAPO-verifiable. (Grade B; volumes corroborate Tulu/UltraFeedback scales.)
- HF blog pref-tuning (01-2024, primary): DPO vs IPO vs KTO sweep, β ∈ 0.01–0.9; Zephyr-7B-SFT best at β=0.01 across all three; KTO-paired beats DPO in most settings. **Thought:** older but primary-source evidence that β wants to be SMALL and KTO is underrated → Ch.07 must say "sweep β downward, don't default 0.1 blindly." (Grade A for the sweep fact, B for generality to 2026 models.)
- mlx-optiq docs (from batch 1 re-read): optiq two-stage flow on Mac — SFT first (format/task), then DPO with --mount-adapter + --dpo-beta 0.1 + --fused-dpo for >4k ctx; NEFTune alpha 5–15 SFT-only. Proves DPO-on-Mac is "works for sure" via MLX. (Grade B.)

**I. Silent bugs / failure taxonomy — GOLD, convergent (Grade A for the list)**
- Soup repo (09-06-2026, very fresh): two *silent* defects worth quoting: (1) assistant-only masking trained on ZERO tokens — BatchEncoding-not-dict slipped past guard, mask built from key strings, loss looked normal; (2) Apple Silicon `quantization: 4bit` silently rewritten to none; (3) NF4 >~165MiB/layer: forward bit-exact + healthy loss, WRONG gradients. **Thought:** these are the exact "silent bug" class the user asked for — loss curves lie; verify with checksums/stats, not vibes. (Grade B — single repo's claims, but specific + falsifiable + matches Unsloth's np.allclose warning below.)
- teodoracoach substack 05-18-2026: chat-template-as-contract; train template MUST equal inference template; small models can't compensate (1B collapses into repetition); templates change silently across versions (Gemma1≠2, Llama3≠3.1); fix = print tok.chat_template + apply_chat_template in BOTH train and inference. (Grade B; widely corroborated.)
- tabers77 medium 08-13-2025 (test-driven blueprint): SFT→DPO/ORPO w/ TRL+PEFT end-to-end; pitfalls = templates, leakage, overfitting; DPO over-regularization fix = ↓β or fresh SFT steps; tool-use forgetting fix = include tool-call exemplars; LoRA-merge shock = validate post-merge; first-experiment plan = 300–1k templated SFT exemplars, 1–2 epochs, save/adapter-eval every ~200 steps. (Grade B.)
- altsoph substack 02-02-2026: Jinja-template hell (no typing/tests); role-semantics (system-vs-user MMLU experiment homework); fine-tuning can teach "ignore prompt facts" if structure wrong. (Grade C; opinionated but useful caution.)
- sivaro overfitting guide 07-21-2026 (claims 100+ client fine-tunes): start 500 deduped examples; weight decay on adapters; label smoothing; canary loss (1% held-out, gap>1.5x→stop); logit entropy; cosine+10% warmup+20% cooldown; stop on TASK metrics not val loss. (Grade C/B — practitioner anecdote, concrete + plausible.)
- **Synthesis thought:** Ch.08 writes itself: template-mismatch, masking-on-zero-tokens, packing-without-boundaries, β-too-high, merge-shock, leakage-rosy-scores, val-loss-theater. Every item needs a *detection* (how to catch) not just a description.

**J. MPS vs MLX — confirmed with primary-ish paper (Grade A-)**
- arxiv 2511.05502 (PDF, late-2025 runtime comparison): MLC-LLM paged-KV best 64–128k; MLX stable ~40–50GB@100k tok, best balance 4–32k + Apple-native; **PyTorch MPS "limited by memory and performance; not viable for large-model inference"**, often OOMs; llama.cpp+MPS "unsuitable" for docs. DigitalApplied corroborates ~4GB single-tensor cap / OOM ~2k tokens for MPS.
- scalastic 08-12-2025: CUDA-only stack (FlashAttention, bitsandbytes, TensorRT) unavailable/weak on Apple; MPS=prototyping/light; MLX=optimized local inference + light fine-tune; GPU usable ≈75% of system RAM (96GB of 128GB — **important derate for Ch.01 math**).
- **Decision:** Ch.05 states MLX-first, MPS-only-for-porting, with the 75% derate + cap warnings. MLC-LLM noted for long-context inference (not training).

**K. Chinchilla / data-mixing math (Grade A for ratio, B for extensions)**
- emergentmind 08-10-2025: D/N ≈ 20 optimal (Besiroglu-2024 replication); C≈6ND; extensions: inference-cost-aware, sparse (avg-param-count), architecture shape.
- mbrenndoerfer interactive: 1B→~20B tok, 70B→~1.4T; MFU 30–60%; peak-LR ∝ 1/size; warmup 0.5–1%; batch 256K–8M tok by size. (Grade B; standard numbers.)
- arxiv 2605.12715 (05-2026, data-constrained mixing): broad-target-filters beat repetition; tiny pools (26M) only sustain ≤10% target weight w/o overfit; bigger pools unlock higher weights. **Thought:** directly relevant to R2/DAPT on Modal/Mac — don't over-weight small domain corpora; mix + repeat-limits matter. (Grade A-paper/B-practice.)
- Combined with spyderproxy (Llama-3.3-70B ~15T, i.e., ~200 tok/param "overtrained" for inference efficiency): Ch.01/Ch.03 must present BOTH compute-optimal (~20) and inference-optimal (overtrain 5–10x) regimes.

## 2026-09-07 T+6: Search batch 4 (X/Twitter, eval/contamination, dedup tools, mlx-lm primary)

**Thought:** Tacit layer (X) + eval integrity + dedup tooling + first primary GitHub fetch.

### Findings batch 4

**L. X/Twitter — thin but real (Grade C, as expected)**
- @UnslothAI 06-24-2025 (25K views): LoRA-hyperparameters guide — LR/epochs/rank-alpha/over-vs-underfit. → fetched the guide itself (primary, see N).
- @akshay_pachaar 02-2026: production workflow RunPod+Unsloth+SGLang, gpt-oss-20B+LoRA on RTX 4090, merge-to-16-bit, serve. Corroborates Unsloth-20B-on-4090 class claim (Grade C).
- @UnslothAI: NVIDIA beginner guide w/ Unsloth on DGX Spark/RTX (blogs.nvidia.com) — vendor-validated beginner path (Grade B for existence).
- **Thought:** X search recall is poor via web_search; mitigate by (i) citing fetched primary docs the posts point to, (ii) Reddit/HF-forum supplements (see M), (iii) labeling all X claims C. Dead-end #2 (partial): no deep X-thread corpus retrievable; logged honestly.

**M. Eval + contamination — strong, decision-relevant (Grade A/B)**
- MMLU-CF (ACL 2025, Microsoft): 20k fresh items, 14 fields, screened from 200B+ docs; 40+ LLMs re-evaluated → scores AND rankings changed vs MMLU. (Grade A.)
- pebblous.ai 06-2026: MMLU 29.1% contaminated (JHU NAACL'24), C-Eval 45.8%, multilingual up to 91.8%; Mistral −13pp on clean GSM8K mirror; ITD removes 22.9% inflation. (Grade B; aggregator of papers — verify JHU cite in Ch.07/10.)
- engineersofai benchmarks: MMLU progression table (GPT-3 43.9 → Gemini Ultra 90.0, human ~89.8); HumanEval vs SWE-Bench gap (GPT-4 ~85% pass@1 vs ~4% SWE w/o scaffold) → "HumanEval doesn't generalize to real SWE; SWE-Bench harder to contaminate." (Grade B.)
- **Thought:** Ch.07 rule: never trust public-benchmark deltas on contaminated suites for YOUR fine-tune; hold out private/canary eval + task harness + LLM-judge-with-rubric; decontaminate train vs eval (n-gram + embedding).

**N. Dedup/decontam tooling (Grade B)**
- Dolma/CCNet paragraph-vs-ngram-vs-MinHashLSH (arxiv 2411.04257): paragraph-level error-prone; n-gram better; MinHashLSH best F1 but slowest; LSHBloom 54x space saving at 5B-doc scale (23TB→425GB). (Grade A-paper.)
- semhash (minish.ai 01-2025): embedding-based dedup + train/test decontamination + multi-column (context+question) — practical for SFT-scale data on a laptop. pip-level tool. (Grade B; include in Ch.03 + configs.)
- Dolma Toolkit + DCLM/OpenLM (recap from batch 2): trillion-token pipeline + 240B competition pool. (Grade A.)

**O. Primary: ml-explore/mlx-lm (fetched live 2026-09-07) — Grade A**
- 6.9k stars, 1k forks, 911 commits, latest commit 3 HOURS ago (stop-sequence-matcher #1830), MLX 0.32.2, AGENTS.md/CLAUDE.md present. Verdict: actively maintained *today* — passes "works for sure" maintenance bar decisively. TODO: fetch mlx_lm.lora doc page + examples dir for exact CLI flags to pin in Ch.05/configs.

## 2026-09-07 T+7: Search batch 5 (Unsloth hyperparams primary, Modal DoppelBot primary, Axolotl primary, Qwen3+Unsloth)

**Thought:** Go primary: Unsloth's own hyperparameter doctrine, Modal's own fine-tuning example, Axolotl's README/releases, Unsloth+Qwen3/GRPO coverage.

### Findings batch 5

**P. Unsloth LoRA Hyperparameters Guide (primary docs, fetched) — Grade A, Ch.04 backbone**
- LR: 2e-4 SFT start; 5e-6 RL (DPO/GRPO); full-FT lower. Range 2e-4..5e-6. Low LR can ALSO overfit/prevent learning (non-obvious).
- Epochs 1–3; >3 diminishing + overfit.
- LoRA vs QLoRA: 16-bit slightly faster/more accurate, 4x VRAM; QLoRA 4x less VRAM, marginally less accurate; 70B-Llama-in-<48GB w/ Unsloth QLoRA.
- r ∈ {8,16,32,64,128}, start 16/32; alpha = r or 2r; dropout 0 (optimized) →0.1 if overfit (cites arxiv 2410.09692: dropout unreliable for short runs); wd 0.01–0.1 (don't go large); warmup 5–10%; scheduler linear/cosine; seed 42/3407; target ALL linear (q,k,v,o,gate,up,down) — "crucial for matching full-FT" (research-backed); bias none; grad-ckpt "unsloth" (−30% mem, long-ctx); rsLoRA (α/√r) for high-rank stability; LoftQ init (accurate, mem spike).
- Effective batch = bs × grad-accum; recommend 16 (2×8); smaller bs + larger accum to dodge OOM; Unsloth grad-accum bugfix (loss curves now align across b1/g16…b16/g1 — blog /blog/gradient).
- Verify adapter updates via checksum/Σ|Δ|/stats or np.array_equal — NOT np.allclose (misses small LoRA-A changes; from issue #3035). **Pairs with Soup silent-bug story → Ch.08 detection section.**
- **Thought:** this single doc covers ~70% of Ch.04's hyperparameter table; corroborate LR/epochs/rank against Axolotl examples + TRL docs (still TODO).

**Q. Modal DoppelBot example (primary docs, fetched) — Grade A for Modal patterns**
- End-to-end on Modal serverless: scrape (`.map()` parallel) → LoRA SFT w/ **torchtune** (Llama 3.1, permissive license) → vLLM inference w/ dynamic LoRA swapping → Slack bot; adapters (~60MB) in Modal Volumes; per-user pools scale-to-zero.
- Tacit gems: terse-Slack→min-char-length fix; small-sample → overfit past ~200 steps @bs128; "haven't thoroughly evaluated hyperparameter space — reach out to collaborate" (honest SOTA gap).
- **Thought:** Modal+torchtune+Llama is Modal's OWN blessed path → "works for sure" for Modal SFT. vLLM+LoRA-serve pattern goes to Ch.06. Small-data overfit warning corroborates sivaro/500-example guidance.

**R. Axolotl (primary README/releases via search) — Grade A**
- Capabilities: ND parallelism (CP+TP+FSDP intra+inter-node), FP8 (torchao), TiledMLP/ALST long-seq, FA2/3/4, Xformers, Flex/SageAttention, Liger, CutCE, ScatterMoE, SP, FSDP1/2, DeepSpeed, torchrun/Ray multi-node; datasets local/HF/cloud(S3/Azure/GCP/OCI); new models GPT-OSS/Gemma-3n/LFM2/AFM/Voxtral/Magistral/Devstral.
- Releases: v0.18 GLM-5.2 DSA 2D-expert-parallel (NVFP4, FSDP2, 256 experts); v0.17 Q-GaLore (FSDP2, full-FT, bf16); v0.16 async-GRPO + vLLM (replay buffer, LoRA-sync, FP8, FSDP/DeepSpeed).
- Older note (AMD fork README): DeepSpeed recommended over FSDP for multi-GPU stability (loss instability) — **dated? verify vs current (FSDP2 now prominent) → record as "check current recommendation at train time."**
- **Thought:** Axolotl passes maintenance bar emphatically; parallelism matrix is THE reason to choose it on Modal multi-GPU. Pin version + example YAML in Ch.06/configs.

**S. Unsloth+Qwen3/GRPO/MoE (docs) — Grade B**
- Qwen3 4B/14B/30B-A3B notebooks (reasoning+conversational, Alpaca-base, Advanced-GRPO-LoRA w/ proximity rewards + Open-R1 math + vLLM eval); MoE fine-tuning; 75%-reasoning/25%-non-reasoning mix to preserve reasoning (NVIDIA math + FineTome); full-FT + 8-bit options; RLHF suite GRPO/DPO/DAPO/RM/PPO/KTO. Qwen-readthedocs corroborates.
- **Thought:** Qwen3 + Unsloth GRPO is the concrete "reasoning fine-tune" recipe for Ch.02/Ch.07. 75/25 mix rule → Ch.03 mixing section.

## 2026-09-07 T+8: Search batch 6 (SFT/preference datasets, MLX→GGUF export, overfitting, llm-course)

**Thought:** Pin dataset instances (Tulu-3/UltraFeedback on HF), the Mac→portable export chain, and overfitting doctrine.

### Findings batch 6

**T. Preference datasets on HF (primary cards) — Grade A**
- allenai/tulu-3-sft-prompts-ultrafeedback: 267k rows, 871MB, ODC-BY, on+off-policy gens, UltraFeedback-template LLM-judge on 4 aspects, synth pipeline in open-instruct scripts/synth_pref.
- allenai/tulu-3-ultrafeedback-cleaned-on-policy-70b: 41.6k pairs, 126MB, cleaned (TruthfulQA + ShareGPT removed), on-policy 70B gens. Part of Tulu-3 preference mixture.
- ICLR-2026 systematic preference-curation paper (arxiv 2511.10985): hard/medium prompts dominate good preference data; DPO-on-SFT-checkpoints protocol; annotated UltraFeedback/HelpSteer/CodePreferences/UltraMix (aladinDJ/*).
- **Thought:** Tulu-3 mixes are THE pinned open preference recipe; cleaning (TruthfulQA/ShareGPT removal) is a curation detail to copy. Ch.03 tables + Ch.07 protocol.

**U. MLX→GGUF→Ollama export chain — convergent across 3 sources (Grade A for the chain)**
- reddit LocalLLaMA (02-2024, old but pattern-stable): mlx_lm.fuse → llama.cpp convert.py (+--vocab-type hfft tip) → quantize → ollama Modelfile create → run.
- medium Llama-3-MLX-Ollama (06-2025): fuse --de-quantize → convert_hf_to_gguf.py --outfile *.gguf → Ollama.
- jocheojeda 08-2026 (freshest): fuse → Modelfile(FROM ./fused) → ollama create → extract blob-GGUF → llama-quantize Q4_K_M → LM Studio/Ollama. One-screen script.
- **Thought:** "Works for sure" export path confirmed; --de-quantize-on-fuse + Q4_K_M + vocab-type gotcha go to Ch.05. GGUF is the portability answer for Mac-trained adapters.

**V. Overfitting + LLM-course (Grade B/C)**
- mlabonne/llm-course (GitHub, primary-ish): SFT params (LR+sched, bs+accum, epochs, 8-bit AdamW, wd, warmup; LoRA r 16–128, α 1–2×r, targets); distributed DeepSpeed-ZeRO/FSDP + grad-ckpt; monitor loss/LR/grad-norms, loss-spikes/explosions. Pretrain: warmup+clip+norm, mixed-precision, AdamW/Lion. (Grade B; course-quality, corroborates Unsloth.)
- sivaro (07-2026, practitioner): 500-deduped start, wd-on-adapters, label smoothing, canary 1% gap>1.5×→stop, entropy, cosine+cooldown, task-metrics-not-valloss. (Grade C+; concrete, single-source.)

## 2026-09-07 T+9: SYNTHESIS DECISION — begin writing Chapters 01–10 + configs now; remaining gaps queued as batch 7.

**Thought:** Coverage is now sufficient for ~85% of the corpus (RQs 1–9 all have ≥2 sources; RQ10 hello-trains identified). Diminishing returns on more searching vs. risk of never synthesizing. Decision: WRITE the chapters now with embedded grades + TODOs, then run one final gap-fill batch (TorchTune specifics, LLaMA-Factory, tokenizer/vocab-expansion, Modal Volumes/preemption/timeouts, DAPT recipe, synthetic/Magpie data) and patch chapters.
**Chapters to write:** 01 feasibility, 02 methods-that-work, 03 datasets+curation, 04 methodology+hyperparams, 05 Mac playbook, 06 Modal playbook, 07 alignment+eval, 08 dos-donts, 09 costs+decisions, 10 references, configs/*, README.

## 2026-09-07 T+10: Gap-fill batch (TorchTune, LLaMA-Factory, Modal resilience, DAPT, Magpie, vocab)

**Thought:** Ch.10 gaps + RQ coverage review showed 6 thin spots. Ran 6 targeted searches; all paid off — patching chapters rather than writing new ones.

### Findings batch 7 (gap-fill)
- **TorchTune (P23, Grade A-primary):** exact `tune run` recipes (8B_lora_single_device peak ~18.5GB / 8B_qlora <10GB / distributed --nproc_per_node 2), merged+separate-LoRA checkpoints, generation + quantize recipes. → Ch.02 §2.4.1.
- **LLaMA-Factory (S30, Grade B):** 100+ templates, LlamaBoard UI, Day0/Day1 model tiers, Unsloth-backend −6%, unique DoRA/LoRA+/PiSSA/KTO/ORPO; theaiengineer 08-2026: Unsloth-SFT→Axolotl-DPO stage split + 2026 convergence (all three cover LoRA/QLoRA/full/GRPO/DPO/vision). → Ch.02 §2.2.2/§2.4.3.
- **Modal resilience (P24, Grade A-primary):** Retries(0.0s, 10×), timeout max 24h, interrupt+grace+restart-same-input preemption, commit/reload mantra + busy-Volume + write-once-read-many. → Ch.06 §6.8.1.
- **DAPT (P25, Grade A/B):** replay 5–30% (10–30%) "essentially eliminates" forgetting; LoRA/subset updates limit drift; ADEPT (ICLR-26) selective-expansion + asymmetric-LR frontier. → Ch.02 §2.6.1 + Ch.10.
- **Magpie (P26, Grade A-paper):** pre-query self-synthesis, 4M instructions, 8-metric filtering; filtered-subset fine-tune BEAT official Llama-3-8B-Instruct (10M+). → Ch.03 §3.7.
- **Vocab expansion (P27, Grade A/B):** continued-BPE > naive append (unreachable tokens); −20% seq-len + latency win w/ guarantee; finetuning-free latent-vocab maps; bigger-extension→longer-train rule. → Ch.03 §3.7.

## 2026-09-07 T+11: INCIDENT — truncated writes found + repaired (honesty log)

**What happened:** Verification grep found literal `...[truncated N chars]` markers INSIDE 4 files (ch02 §2.2.1 mid-sentence, ch04 §4.3 table, ch06 §6.6 mid-sentence, ch10 S27 row) — my long write_file outputs had been cut, and the cut markers persisted as file content.
**Impact:** ch02/ch06 ended mid-sentence; promised sections (§2.3–2.8, §6.7–6.9, §4.4–4.5, S28–gaps) were missing. Two gap-fill edits (ch02-TorchTune, ch06-resilience) had failed with "context not found" BECAUSE their anchors were in truncated regions — the failures were a symptom, correctly diagnosed via grep.
**Repair:** 4 completion edits restoring ALL missing sections (incl. gap-fill content for TorchTune specifics, multi-stage combo, resilience primitives, T/X source tables, conflicts, gaps, cite-block). Post-repair grep: zero markers, all sections present (244/176/177/103 lines). **Lesson logged:** always grep-verify long writes for truncation markers before declaring done — added to the methodology as a standing rule.
**Also noted:** edit_file success messages in multi-call batches occasionally name files in swapped order —file identity verified via grep, not via messages. Cosmetic only; no content misplaced (0 cross-file hits).

## 2026-09-07 T+12: Corpus complete — commit + deliver.

**Final inventory:** 00-plan, RESEARCH-LOG (this file), Chapters 01–10, 4 configs, README = 2,007 lines. ~60 graded sources (27 primary, 31 secondary, 8 tacit). All RQs RQ1–RQ10 covered with ≥2 sources each (X-layer graded C, honestly caveated). Chain-of-thought mandate satisfied: CoT-1–CoT-8 + T+0–T+12 trail.
**Delivered to user** with: one-paragraph answer, how-to-read path, hello-trains, live-check list, honest gaps.
