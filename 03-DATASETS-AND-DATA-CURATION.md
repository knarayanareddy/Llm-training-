# Chapter 03 — Datasets & Data Curation: Types, Catalogue, and How to Curate the Best Data
> **RQs:** RQ4 (dataset SOTA), RQ5 (curation pipeline). **Thesis (Grade A): data is >50% of outcome.** "100 carefully annotated examples can outperform 10,000 noisy ones" (meta-intelligence 2026); "model-based filtering + clever mixing beats baselines" (DCLM); "broad filters beat repetition" (2026 scaling paper). This chapter is the longest for a reason.

---

## 3.0 The data-regime map (what data for what training)

| Regime | Data type | What it looks like | Scale | Quality bar | Canonical open sources |
|--------|-----------|--------------------|-------|-------------|------------------------|
| **R1 pretrain** | Unlabeled web/code/math/books at trillion-token scale | Raw documents, deduped + filtered | 20+ tok/param (100M→2B … 7B→140B+ … 70B→1.4T+) | Filtered, deduped, PII-scrubbed, decontaminated, mixed | FineWeb / FineWeb-Edu, Dolma, RedPajama-V2, DCLM pool, The Stack v2, OpenWebMath/FineMath, Wiki, Gutenberg |
| **R1-continued / R2 DAPT** | Domain unlabeled + general replay | Your PDFs/repos/tickets + FineWeb-Edu-class replay | 100M–10B domain tokens | Same pipeline at small scale + mix discipline (≤10–30% domain if pool small) | Your corpus + any R1 source as replay |
| **R3 SFT** | (prompt → ideal response) instruction pairs, templated | Chat JSONL w/ roles, Alpaca/ShareGPT/ChatML | 500–1M (comfort 5–100k; start 300–1k) | Correct, consistent style, deduped, leakage-free, template-canonical | Tulu-3-SFT-Mix 940k, OpenAssistant, Magpie 1M+, Alpaca-class, **your own 300–5k** |
| **R4 preference** | (prompt, chosen, rejected) triplets or binary labels | DPO/ORPO pairs; KTO thumbs | DPO ≥10k, comfort 50–100k; RM 50–500k | Hard/medium prompts, consistent judge, no leakage | Tulu-3 pref mix, UltraFeedback 64k, HelpSteer, CodePreferences, UltraMix |
| **R4 verifiable (GRPO)** | (prompt, verifier) | Math/code with checkers | 1k–100k+ | Correct verifier + clean prompts | Open-R1 math, NVIDIA math-reasoning, your unit tests |
| **Eval (all)** | Held-out + canary + task harness | Disjoint from train, private, versioned | 100–2k+ | **Never in train** (n-gram + embedding checked) | Your own (mandatory) + public suites (MMLU-CF > MMLU) |

**The single most important data decision (Grade A): match data TYPE to regime.** SFT pairs don't fix missing pretrain knowledge (that's R2 or RAG); more pretrain tokens don't fix format compliance (that's R3); SFT can't do preference shaping (that's R4). Mismatched data is the #1 "we trained and nothing improved" cause.

---

## 3.1 Pretraining datasets — the 2026 catalogue (open, with licenses)

### 3.1.1 The default stack (memorize this)

> **Common Crawl (raw web, the foundation) → quality-filtered (FineWeb-Edu / Dolma-class / DCLM-class) → + code (Stack v2) + math (OpenWebMath/FineMath) + Wiki + StackExchange + Books (Gutenberg).** (spyderproxy 05-2026 synthesis; Grade A — every open recipe is a variant of this.)

### 3.1.2 Catalogue table (sizes approximate, verify live on HF/dataset cards)

| Dataset | Tokens / docs | What it is | Quality mechanism | License | Use when / avoid when |
|---------|--------------|------------|-------------------|---------|----------------------|
| **FineWeb** (HF) | **15T tokens**, 44TB, 96 CC snapshots | Filtered Common Crawl, the full corpus | Heuristic + dedup + PII pipeline | **ODC-By** (commercial-friendly w/ attribution) | Default pretrain base at scale; avoid raw (use -Edu when compute-bound) |
| **FineWeb-Edu** | **1.3T** subset of FineWeb | Educational-value classifier slice | Edu classifier on top of FineWeb | ODC-By | **Compute-bound training** (higher bench-per-token); avoid as SOLE source (overfits knowledge, loses elsewhere — Group-MATES finding) |
| **FineWeb-2** | 1000+ languages | Multilingual CC extract + filtering | Per-lang pipeline | ODC-By | Multilingual pretrain; +FineWeb2-HQ (10% HQ slice, 20 langs) when compute-bound |
| **Dolma** (AllenAI/OLMo) | **~3T tokens** (11TB clean from ~200TB raw) | Web + code + scholarly mix | trafilatura/custom parse, heuristic + model filters, PII, multi-level dedup | Apache-2.0 code; data ODC-By-ish (attribute sources) | Reproduce OLMo recipe; great documented mix ratios |
| **RedPajama-V2** (Together) | 30T+ tokens (largest open) | Web + code + books + Wiki + more | Quality signals + filtering | **Apache-2.0** | Max-scale open pretrain; quality-filter aggressively (raw is noisy) |
| **DCLM pool** (DataComp-LM) | **240B-token** standardized pool | Competition pool from CC | The *baselines* are the lesson (heuristic+dedup+model-filter beats C4/FineWeb/RP) | Open (competition) | Ablate YOUR filtering ideas cheaply; adopt winning recipes |
| **The Stack v2** (BigCode) | **~900B tokens** code | GitHub code + issues, license-filtered | **OSI-license-only** filter + PII scrub on commits/issues | Varies-per-file (only permissive included) | Code pretrain; THE license-safe code choice |
| **StarCoderData** | ~250B+ | Code + issues + notebooks | Filters + PII | BigCode terms (check current) | Code alternative/supplement |
| **OpenWebMath** | ~15B | Math web text | Math classifier + filtering | Open | Math capability slice |
| **FineMath** | 4B–50B+ (versions) | Math (web + synthetic) | Classifiers + synthesis | Open | Math alternative; check version |
| **Wikipedia** | ~5–10B (EN; more multi) | Encyclopedia | Human-curated | **CC-BY-SA** | Always include (knowledge anchor); tiny, high-quality |
| **StackExchange** | ~10–20B | Q&A | Votes as quality signal | CC-BY-SA | Instruction-adjacent knowledge; great for QA shape |
| **Project Gutenberg** | ~5–10B | Public-domain books | PD = clean license | **Public domain** | Long-form fluency; books signal |
| HPLT 2.0 | 4.5T / 75 langs | Multilingual web | Pipeline + filters | Open | Multilingual scale |
| Madlad-400 | 400 langs | Multilingual CC | Audited LangID + filters | Open (audit notes) | Multilingual breadth |
| OSCAR 23.01 | Multilingual CC | Web extract | Classifiers + dedup | Open | Multilingual alternative |
| The Pile (825GB, legacy) | 825GB | 22-source mix (2020) | Dated filters | Varies | **Legacy reference only** — superseded by FineWeb/Dolma-class for new runs |

### 3.1.3 License traffic light (commercial use — Grade B, verify with counsel for production)

| Green (go) | Yellow (attribute + check) | Red (avoid for commercial) |
|------------|---------------------------|----------------------------|
| ODC-By (FineWeb/-Edu/-2, Tulu mixes): attribute, fine | CC-BY-SA (Wiki, SE): share-alike considerations for *data* (model-output implications debated — get advice) | CC-NC / research-only corpora |
| Apache-2.0 (RedPajama-V2, Dolma tooling) | Stack v2 per-file licenses (all OSI-approved, but track provenance) | Books3 (copyright) |
| MIT / public domain (Gutenberg) | Model-generated data (Magpie-class): check generator model's terms (some restrict) | Pre-2024 LAION-5B (CSAM/toxicity issues) |
| | Llama-family *model* license (community, not Apache) — separate from data | News scrapes / NYT-class (litigation: NYT-v-OpenAI unsettled) |

**EU AI Act duties (Grade B):** respect opt-out signals (robots.txt, llms.txt), publish training-data summary. US fair-use for training is **unsettled** — don't treat any blog's legal take as advice.

### 3.1.4 Mix ratios — what open recipes actually use (starting points, then ablate)

There is no universal mix; but open recipes cluster (Grade B — from Dolma/Llama-2-card/DCLM reporting + 2026 scaling paper):

- **General pretrain:** ~50–70% filtered web (FineWeb-Edu-weighted when compute-bound) + ~10–20% code + ~5–10% math + ~5% Wiki/SE + ~5–10% books + small multilingual.
- **Compute-bound (<1B, your case):** overweight Edu/quality (FineWeb-Edu / DCLM-best / FineWeb2-HQ) — "baseline parity at ~15% tokens" (multilingual HQ paper) — but keep diversity (Group-MATES: pure-edu overfits).
- **R2/DAPT:** domain 10–30% if pool small (≤100M), up to 50%+ only with big pools; ALWAYS general replay (else catastrophic forgetting — the "can't do math after medical SFT" meme is real).
- **How to find YOUR mix cheaply:** proxy-model ablations (train 10–100M models on candidate mixes, 1–5B tokens each, compare on YOUR evals) — the DoReMi/Group-MATES lineage. On Modal this is $1–20 per ablation (T4/A10). **Don't guess a 7B mix; measure a 100M mix.**

---

## 3.2 SFT datasets — catalogue + what "good" looks like

### 3.2.1 Open SFT datasets (2025–26 standard)

| Dataset | Size | What | License | Notes |
|---------|------|------|---------|-------|
| **Tulu-3-SFT-Mix** (AI2) | **940k** | SOTA-open instruction mix | ODC-By | **The open standard.** Pair with UltraFeedback for DPO. Decontaminate vs YOUR evals. |
| Magpie-class (Llama-gen) | 1M+ | Model-generated instructions | Check generator terms | Scale + diversity; quality varies; filter hard |
| OpenAssistant Conversations | ~160k+ msgs | Human multilingual convos | Apache-2.0 | Human tone; multilingual |
| Alpaca-class / Dolly / Vicuna-class | 15–70k | Early instruction sets | Varies (some NC!) | **Legacy** — fine for hello-trains, not SOTA |
| FineTome(-Full) | ~200k+ | High-quality filtered mix | Open | The 25% non-reasoning in Unsloth's 75/25 Qwen3 recipe |
| NVIDIA math-reasoning | varies | Math CoT | Open | The 75% reasoning in same recipe |
| **YOUR 300–5k** | small | Your task, your voice, your edge cases | yours | **Highest ROI per example. Always include.** |

### 3.2.2 Anatomy of a good SFT example (checklist — Grade A wisdom)

- [ ] **Correct** — an expert would sign it. (1 wrong example teaches confident wrongness.)
- [ ] **Templated** — rendered with the EXACT chat template used at inference (Ch.08 #1 silent bug).
- [ ] **Response-shaped** — the assistant message looks like desired outputs (length, format, headers, citations, tool-call JSON). SFT teaches SHAPE.
- [ ] **Diverse** — covers intents, lengths, difficulties, edge cases, refusals, multi-turn. (Stratify: easy/medium/hard; IDK/refusal ~5%.)
- [ ] **Deduped** — no near-dup prompts (semhash ≥0.9) or templated spam (else mode collapse).
- [ ] **Decontaminated** — zero n-gram/embedding overlap with eval (else rosy theater).
- [ ] **Right-sized** — 512–1k tokens typical; long examples only if long outputs are the task.
- [ ] **Balanced** — no 90/10 intent skew unless production is 90/10; weight hard/rare classes.

### 3.2.3 Building custom SFT data (4 methods, cheapest-first)

1. **Curate + rewrite yours (best ROI):** tickets/docs/QA → (prompt, ideal response) by template + expert edit. Target 300–1k v1. Cost: expert-hours. Quality: highest.
2. **Distill from a frontier model (fast scale):** your prompts → frontier completions → EXPERT FILTER/EDIT (never raw). Watch generator ToS. Cost: API $$. Quality: good-if-filtered.
3. **Self-play / role-play (dialogue):** customer-LLM × agent-LLM with personas → filter → expert spot-check. Good for multi-turn. (medium/DSC guide pattern.)
4. **Synthetic-from-scratch (Magpie-style):** generate instructions from base model + completions + heavy filtering. Scale play; needs the full curation pipeline below.

**Data flywheel (production):** collect live queries + failures → add to dataset monthly → re-tune → redeploy. The dataset is a living asset, not a one-time artifact.

---

## 3.3 Preference datasets — catalogue + curation

| Dataset | Size | Notes |
|---------|------|-------|
| Tulu-3 preference mixture (AI2) | 300k+ (mix of below-class) | **Pinned open recipe.** On+off-policy, UltraFeedback-template judge, 4 aspects. |
| allenai/tulu-3-sft-prompts-ultrafeedback | 267k rows, 871MB, ODC-By | Prompts + multi-model gens + judge. |
| allenai/tulu-3-ultrafeedback-cleaned-on-policy-70b | 41.6k pairs, 126MB | Cleaned (TruthfulQA + ShareGPT removed), on-policy 70B. **Copy the cleaning.** |
| UltraFeedback (openbmb) | 64k pairs | The classic DPO starter. |
| HelpSteer / HelpSteer3 | 10k–40k+ | Multi-attribute (helpfulness, correctness, coherence, complexity, verbosity). |
| CodePreferences / Code-Preference-Pairs | varies | DPO for code. |
| UltraMix / annotated mixes (aladinDJ/*) | varies | ICLR-2026 annotated (difficulty + input-quality labels). |

**What makes preference data GOOD (ICLR-2026 findings, Grade A-paper):** hard/medium prompts dominate effective sets (easy prompts teach little); input quality high; judge consistent (same rubric, calibrated); chosen/rejected GAP meaningful (near-ties = noise); no leakage into eval; SFT-checkpoint-then-DPO protocol (don't DPO a raw base).

**Building your own pairs:** (a) sample 2+ completions per prompt from your SFT model (on-policy — matches Tulu-3-cleaned pattern) → human or calibrated-LLM judge picks winner + writes why; (b) SFT-model vs frontier-model pairs (off-policy, bigger gap, distribution shift — mix with on-policy); (c) human-written chosen vs model rejected (expensive, highest signal). Minimum viable: **10k pairs**; comfort: **50–100k**.

---

## 3.4 The curation pipeline — stage by stage (steal this)

The 2024–26 standard pipeline (Dolma + FineWeb + DCLM convergent; Grade A):

```
0. GOVERN ......... license check per source → provenance log → opt-out respect (robots/llms.txt) → PII policy
1. COLLECT ........ CC snapshots (FineWeb: 96) / HF downloads / your crawl (proxies for scale) / your private corpus
2. EXTRACT ........ HTML→text (trafilatura / resiliparse / custom) → boilerplate strip → encoding normalize
3. CLEAN (heur) ... language ID (FastText) → length/char/word-shape heuristics → toxic-URL/blocklist → normalize whitespace
4. QUALITY (model)  edu/quality classifiers (FineWeb-Edu-style / FastText / Transformer) → threshold (keep 10-15% for HQ slices)
5. PII ............ regex + model scrub (emails in commits, phones, IDs) — imperfect but mandatory; re-check code/issues
6. TOXICITY ....... classifiers (Dolma-class) → drop/quarantine (keep a receipt: what % dropped, why)
7. DEDUP .......... exact (hash) → fuzzy (MinHash/SimHash/LSHBloom @5B+ docs) → semantic (semhash @SFT scale)
8. DECONTAM ....... n-gram (13-gram-class) + embedding overlap vs ALL evals (public + private) → remove hits
9. MIX ............ domain weights (proxy ablations) → interleave/shuffle → repetition caps (≤4x danger zone)
10. TOKENIZE ...... base tokenizer (NEVER retrain for SFT/DAPT unless vocab-expansion planned) → pack w/ boundaries → cache
11. DOCUMENT ...... datasheet: sources, %, filters, thresholds, dedup rates, license table, version hash
```

### 3.4.1 Stage notes with teeth

- **Extract:** trafilatura is the documented workhorse; main-content isolation beats raw-text dumps by large margins. Keep URL/domain metadata (needed for blocklists + decontamination forensics).
- **Heuristic clean:** C4-style rules (terminal punctuation, length bands, symbol ratios, dedup-line fractions) are still the cheap first pass. FastText LangID before everything (English filters on non-English = garbage).
- **Model quality:** the DCLM lesson — a trained quality filter on YOUR objective beats generic "clean" text. For compute-bound runs, aggressive thresholds (top 10–15%) match full-data baselines. For general runs, moderate thresholds preserve diversity. **Ablate the threshold on proxy models; don't copy a number.**
- **PII:** Dolma explicitly scrubbed commit emails; do the same for issues/tickets/Slack (DoppelBot-class data!). Regex (email/phone/ID patterns) + a PII classifier; sample-audit 500 docs manually. Log residual risk.
- **Dedup math:** MinHashLSH best F1, slowest, 23TB index @5B docs; LSHBloom same job in 425GB (54× saving) — use LSHBloom-class at scale. At SFT scale (thousands–millions), **semhash** (embedding, threshold 0.9, multi-column context+question) on a laptop. Always dedup WITHIN train AND train-vs-eval (the latter is decontamination).
- **Decontamination:** 13-gram overlap (standard) + embedding ≥0.9 review queue. MMLU is 29% contaminated / C-Eval 46% / multilingual to 92% (JHU) — assume YOUR web-mined SFT overlaps something; check, don't hope. Keep a `decontam_report.md` (hits, action, before/after eval deltas).
- **Mix:** see §3.1.4. Interleave deterministically (seeded) so runs are reproducible; log exact weights + seed in the datasheet.
- **Tokenize:** SFT/DAPT/R4 = base tokenizer, always (else embedding mismatch). Packing only with boundary masking. Cache tokenized Arrow/binidx (Axolotl preprocess-once pattern). R1 = train your own BPE (tiktoken-class / HF tokenizers, 32k–128k vocab) on a representative sample.
- **Document:** the datasheet IS the deliverable. Future-you (and auditors, and the EU) need: source list + %, every filter + threshold, dedup/decontam rates, license table, tokenizer + template versions, seed, code hash. Dolma's paper table-of-contents is the format to copy.

### 3.4.2 Tool pointers (pinned names to fetch at train time)

| Job | Tool | Scale | Note |
|-----|------|-------|------|
| Trillion-token pipeline | **Dolma Toolkit** (AllenAI) | R1/R2-large | Download CC → filter → dedup → analyze; replicate Dolma |
| Filter ablation | **DCLM / OpenLM** (DataComp-LM) | R1-ablations | 240B pool + recipes; treat filtering as an experiment |
| HTML extract | **trafilatura** (+ resiliparse) | any | Documented workhorse |
| LangID | **FastText** lid | any | First filter, always |
| Quality clf | FineWeb-Edu-style / FastText / small Transformer | any | Train on YOUR definition of quality |
| Exact dedup | hashing (SHA/MD5 of normalized text) | any | Cheap, do first |
| Fuzzy dedup | MinHash/SimHash; **LSHBloom** @billions | R1/R2 | 54× space win at 5B docs |
| Semantic dedup | **semhash** | SFT/R4 | pip tool; train/test + multi-column |
| Decontam | n-gram scan + semhash vs evals | all | Report + remove, don't silently keep |
| Tokenize/cache | HF datasets + Arrow; Axolotl preprocess; tiktoken/BPE for R1 | all | Cache once, train many times |

---

## 3.5 How much data? (the numbers table)

| Task | Minimum viable | Comfortable | Notes |
|------|---------------|-------------|-------|
| SFT new behavior (niche) | **300–1k** excellent examples | 5–10k | 100 great > 10k noisy; 1–3 epochs |
| SFT broad instruction | 10k+ | **100k–1M** (Tulu-3-Mix 940k) | Diversity + difficulty mix |
| DPO alignment | **10k pairs** | 50–100k | Hard/medium prompts; β swept small |
| RM training (PPO) | 50k comparisons | 100–500k | Frontier-lab territory |
| GRPO reasoning | 1k+ verifiable | 10–100k+ | Verifier quality >> quantity |
| R2 DAPT | 100M tokens | 1–10B | + replay; weight by pool size |
| R1 SLM 100M | 2B (Chinchilla) | 2–10B | $5–40 on Modal |
| R1 1B | 20B | 20–200B | $100–1k |
| R1 7B+ | 140B+ | 1–15T | $10k+ — not a side project |

---

## 3.7 Synthetic data at scale (Magpie method) + vocabulary expansion (gap-fill, Grade A-papers)

**Magpie (ICLR 2025) — self-synthesis without seeds or prompt engineering:** feed an aligned LLM (e.g., Llama-3-Instruct) ONLY its pre-query template → it auto-regressively generates a user instruction (implicit memorization of instruction distribution) → wrap with post+pre-query templates → generate response. 4M instructions demonstrated; extensions for filtering (8 metrics, 6 off-the-shelf configs), multi-turn, preference, domain-specific, multilingual. **Killer result: Llama-3-8B-base fine-tuned on a FILTERED Magpie subset OUTPERFORMED official Llama-3-8B-Instruct (10M+ instances)** — filtering >> raw scale, again. **Operational takeaway:** generate 100k–1M raw with YOUR base's template, filter hard (quality/diversity/difficulty), expert-audit samples, then train. Never train on unfiltered synthetic (it distills the generator's weaknesses too).
**Vocabulary expansion (2025–26 papers):** (1) Naive append (train domain tokenizer, add non-overlapping tokens) wastes capacity — many tokens unreachable/unused; **continued-BPE training** (continue merge-learning on domain data) tokenizes more efficiently + open toolkit for byte/SentencePiece BPE via HF (arxiv 2512.03989). (2) Principled augmentation shortens sequences **up to 20%** + cuts latency with quality preserved, with never-decreases-efficiency guarantee (arxiv 2509.26124, e-commerce). (3) Finetuning-free expansion possible via learned hidden→embedding maps (ICLR-2025 latent-vocab paper; Arabic 40.2% vs 41.3% adoption). **Rule: bigger extension → longer training needed.** Only expand for genuine fertility pain (code/multilingual/jargon); else keep base vocab (Ch.03 §3.4).

## 3.6 Chapter 03 checklist

- [ ] Data TYPE matches regime (R1-unlabeled / R3-pairs / R4-pairs-or-rewards / eval-held-out).
- [ ] Every source has a license entry (green/yellow/red) + provenance log.
- [ ] Pipeline stages 0–11 run or explicitly waived-with-reason; datasheet written.
- [ ] Dedup within-train + decontam vs-eval done, reports kept.
- [ ] Mix weights chosen by proxy ablation (R1/R2) or task stratification (R3/R4), seeded + logged.
- [ ] Tokenizer = base (R2/R3/R4) or trained-BPE (R1); template canonical; packing masked.

*Next: Chapter 04 — the end-to-end training methodology with the full hyperparameter doctrine.*
