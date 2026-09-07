# Chapter 06 — Modal Playbook: Serverless CUDA Training That Works
> **Scope:** Modal (T4→B300, Volumes, secrets, timeouts, preemption). **Doctrine: Unsloth for 1-GPU speed, Axolotl for multi-GPU/prod, TRL for custom, TorchTune for PyTorch-native.** Pricing: §1.3.2 (live-check always).

---

## 6.0 Mental model: Modal in 90 seconds

```python
import modal
app = modal.App("llm-train")
img = modal.Image.debian_slim().pip_install("torch", "transformers", "peft", "trl", "unsloth", ...)
vol = modal.Volume.from_name("llm-vol", create_if_missing=True)  # PERSISTENT (checkpoints/data/cache)
secret = modal.Secret.from_name("huggingface-secret")              # HF_TOKEN, WANDB_API_KEY

@app.function(image=img, volumes={"/data": vol}, secrets=[secret], gpu="A10G", timeout=6*3600)
def train(cfg: dict):
    ...  # download/tokenize/train/save to /data/...; vol.commit() often!
```
- **Image** = env-as-code (rebuilds cached; pin versions).
- **Volume** = the only thing that survives (commit explicitly; `vol.commit()` after writes that matter).
- **Secrets** = tokens, never in code.
- **gpu=** T4/L4/A10G/A100/H100(+count `:4`, ≤8; A10 ≤4) — the cost lever.
- **timeout=** up to 24h-class; **preemption is default** → checkpoint-resume is mandatory, not nice-to-have.
- **Billing** = per-second active + CPU/mem/storage; $30 free tier; region multiplier 1.5–1.75× if pinned.

---

## 6.1 Setup (once) + project layout

```bash
pip install modal && modal setup  # browser auth; creates ~/.modal.toml
modal secret create huggingface-secret HF_TOKEN=hf_... WANDB_API_KEY=...  # names must match code
mkdir -p modal-llm/{configs,data,scripts} && cd modal-llm
```
Layout: `app.py` (Modal functions), `configs/*.yaml` (Axolotl/Accelerate), `scripts/*.py` (train/eval/export), `data/` (local staging; large data lives on the Volume).

---

## 6.2 Path A — 1-GPU Unsloth SFT (the 80% path)

### 6.2.1 app.py (Unsloth SFT on A10G — annotated)

```python
import modal
app = modal.App("sft-unsloth")
img = (modal.Image.debian_slim(python_version="3.11")
       .pip_install("torch", "unsloth", "unsloth_zoo", "trl", "peft",
                    "transformers", "datasets", "accelerate", "bitsandbytes",
                    "wandb", "huggingface_hub"))
vol = modal.Volume.from_name("sft-vol", create_if_missing=True)

@app.function(image=img, volumes={"/data": vol},
              secrets=[modal.Secret.from_name("huggingface-secret")],
              gpu="A10G", timeout=6*3600)
def train(run_name: str = "run1"):
    import os; os.environ["HF_TOKEN"] = os.environ["HUGGINGFACE_TOKEN"]
    from unsloth import FastModel
    from trl import SFTTrainer
    from transformers import TrainingArguments
    from datasets import load_dataset
    # 1. data (from Volume — uploaded once, see §6.5)
    ds = load_dataset("json", data_files={"/data/ds/train.jsonl"})["train"]
    # 2. model (4-bit QLoRA; cache on Volume via HF_HUB_CACHE=/data/hf-cache — set in image env)
    model, tok = FastModel.from_pretrained("unsloth/llama-3.1-8b", max_seq_length=2048, load_in_4bit=True)
    # 3. template + mask responses-only (Ch.08 #1-2 — non-negotiable)
    # 4. LoRA: r16 α16 all-linear dropout0; args per Ch.04 (lr2e-4, 1-3ep, eff-bs16, paged_adamw_8bit, seed3407)
    # 5. train; save adapter + tokenizer to /data/runs/<run_name>/; vol.commit() — via modal.Volume commit API
    return {"run": run_name, "status": "see W&B + /data/runs/<run_name>/"}
```
Run: `modal run app.py::train --run-name run1`. Smoke first: 1% data / 50 steps / T4 (`gpu="T4"`) — <$0.50.

### 6.2.2 Cost + time expectations (Grade B/C — measure yours)

- 7–8B QLoRA 5k ex: A10 ≈ 0.5–2h ≈ **$0.55–2.20**; Llama-8B bench 3.2h/A100-40GB ≈ **$6.70**.
- 70B QLoRA: H100 ≈ 4h ≈ **$16** (Unsloth) — the cheapest 70B-tune that exists outside free tiers.
- Always inside-or-near the $30 free tier for 7–14B SFT. **Set a spend alert + `modal app stop` discipline.**

---

## 6.3 Path B — Multi-GPU Axolotl (the production path)

### 6.3.1 The 4-stage architecture (AI Engineering Academy pattern — Grade A)

```
STAGE 1 preprocess (1 GPU, once) → tokenize+cache to Volume
STAGE 2 train (N GPUs, accelerate multi_gpu, bf16) → adapters to Volume
STAGE 3 merge (1 GPU, ~30 min) → fused model to Volume
STAGE 4 infer (1 GPU, spot-check) → smoke before serving
```

### 6.3.2 app.py (Axolotl multi-GPU — annotated core)

```python
@app.function(image=AXOLOTL_IMAGE, volumes={"/data": vol}, secrets=[hf_secret],
              timeout=24*3600, gpu="a100-80gb:4")
def train_model(config_path: str = "/data/config.yml"):
    import os, subprocess
    os.environ["HF_TOKEN"] = os.environ["HUGGINGFACE_TOKEN"]
    os.environ["WANDB_PROJECT"] = "my-llm"
    # write/refresh /data/config.yml from configs/llama-8b-qlora-fsdp.yaml (repo-pinned — see configs/)
    cmd = ["accelerate", "launch", "--multi_gpu", "--num_processes", "4",
           "--num_machines", "1", "--mixed_precision", "bf16",
           "--dynamo_backend", "no",  # stability (per tutorial)
           "-m", "axolotl.cli.train", config_path]
    subprocess.run(cmd, check=True)
    # commit Volume; return run summary
```
Config: start from `configs/axolotl-llama-8b-qlora.yaml` (this repo) — LoRA r16 α16, sample_packing false→true (masked), FSDP2/DeepSpeed per Ch.02, lr 2e-4, 1–3 epochs, seed 42, W&B on.

### 6.3.3 Multi-GPU rules (Grade A)

- **Preprocess once on 1 GPU** (why pay 4× for tokenization?).
- **N=GPUs divisibility:** seqlen × heads × N constraints (Axolotl errors are cryptic — check SP degree + head counts first).
- **FSDP2 vs DeepSpeed:** both first-class in Axolotl; older note preferred DeepSpeed for stability — **check current Axolotl recommendation at train time** (FSDP2 now prominent + FSDP2-swap-to-CPU for QLoRA VRAM).
- **Cost:** 4×A100-80GB ≈ $10–14/hr → price the run BEFORE launch (hours × rate × region); checkpoint every 15–30 min (preemption!).

---

## 6.4 Path C — TorchTune on Modal (Modal's blessed path)

- Follow the **DoppelBot** structure (modal.com/docs/examples/llm-finetuning + github.com/modal-labs/doppel-bot): scrape→torchtune-LoRA→vLLM-LoRA-serve→app.
- Torchtune recipes: full-FT + LoRA + QLoRA + DPO for Llama-class; PyTorch-idiomatic; FSDP2 native.
- Small-data warning (Modal's own): past ~200 steps @bs128 = overfit on small samples — corroborates Ch.04 (epochs 1–3, canary discipline).

## 6.5 Data on Modal (Volumes done right)

- **Upload once:** `modal volume put sft-vol local_ds/train.jsonl /ds/train.jsonl` (or write via a function). Large downloads (FineWeb slices, base models) happen INSIDE a function straight to `/data` (datacenter bandwidth, not your laptop).
- **Cache on Volume:** set `HF_HUB_CACHE=/data/hf-cache` (+ `TRANSFORMERS_CACHE`, `HF_DATASETS_CACHE`) so base models/tokenized Arrow persist across runs (cold-start killer fix).
- **Tokenize once:** Axolotl preprocess → cached Arrow on Volume → all later runs skip it.
- **Commit:** `vol.commit()` after stage outputs (preprocess/train/merge). Assume the container WILL die; the Volume is the project.
- **Version:** `/data/runs/<date>-<run>-<hash>/` (config + adapter + logs + eval scores). Never overwrite `latest/` without a copy.

## 6.6 Sweeps + eval at scale (Modal's superpower)

- **HP sweeps:** `.map()` over configs (LR × rank × β) on T4/A10, short runs, kill losers early (Modal's hp_sweep_gpt early-stopping pattern). A 12-config LR×rank sweep on 8B ≈ 12 × 20 min × $1.10/hr ≈ **$4.40** — do it.
- **Eval rollouts:** `.map()` over eval prompts with vLLM/Unsloth inference; aggregate scores centrally. GRPO rollouts + reward compute fan out the same way (rollout workers → reward scorers → trainer).
- **Rules:** idempotent workers (retry-safe), results to Volume (committed), kill-switch on cost (max concurrent + spend alert), seeds logged per shard.

## 6.7 Serve (Modal inference — the DoppelBot pattern, Grade A-primary)

- **vLLM + dynamic LoRA swap:** one engine, many adapters (`LoRARequest` per user/model; Modal parameterized classes scale-to-zero per pool). GPU: L40S/A10 for 7–14B-Q4, A100/H100 for 70B-class.
- **Rules:** cold starts seconds→60s+ (first request warms; GPU-mem snapshots alpha for single-GPU fits); cache weights on Volume + `modal.enter()` load-once; 24/7 big-GPU = $$ (H100 ≈ $2.8k/mo — burst or Mac-serve instead); load-test BEFORE launch (concurrency × seq-len × $/s).

## 6.8 Failure playbook + bill hygiene (Grade A — Modal-official resilience)

### 6.8.1 The resilience primitives (copy this — Modal docs, gap-fill verified)
```python
retries = modal.Retries(initial_delay=0.0, max_retries=10)  # restart immediately, up to 10×
@app.function(..., volumes={"/data": vol}, retries=retries, timeout=24*3600)  # timeout max = 24h
def train(...):
    latest = find_latest("/data/runs/<run>/ckpt-*")  # resume-from-latest on EVERY start
    ...train with periodic checkpoint→Volume + commit...   # idempotent stages (skip finished chunks)
```
- **Preemption (official):** ALL functions preemptible by default (Sandboxes except GPU ones); Modal sends interrupt → exit handler runs in grace period → function RESTARTS on same input. Likelihood grows with duration — long runs MUST tolerate it.
- **Volumes mantra:** writers COMMIT, readers RELOAD; commit only complete artifacts; close handles before reload (busy-Volume error otherwise); fit = write-once/read-many (checkpoints/weights/caches), not shared-mutable files.
- Envelope: 10 retries × 24h ≈ 10 days worst-case before manual restart (official long-training example).

### 6.8.2 Failure table
| Failure | Symptom | Response |
|---------|---------|----------|
| Preemption/timeout | run restarts mid-way | resume-from-latest must JUST WORK (chaos-test on smoke: kill mid-run, verify) |
| OOM (CUDA) | alloc-fail traceback | §2.2.3 ladder (bs↓/accum↑/ckpt/seq↓/rank↓/smaller GPU-tier-up); log peak-mem |
| NaN/spikes | loss garbage | LR÷3, clip 1.0, scan data (Ch.04 §4.3); checkpoint BEFORE the spike = rollback |
| Region surprise | invoice > estimate | check region flag; unpin or budget ×1.75 (Ch.09) |
| Cold-start slowness | first-req minutes | Volume caches (HF/tokenized), enter-load-once, smaller image |
| Divisibility errors (Axolotl) | cryptic NCCL/shape fails | GPUs × seqlen × heads check; SP degree ↓; single-GPU repro first |

### 6.8.3 Cost guardrails
Spend alert + `modal app stop` discipline; smoke-on-T4 rule (<$1); sweep budgets pre-approved; 4×A100-80GB ≈ $10–14/hr — price BEFORE launch; stop idle endpoints (scale-to-zero ≠ instant); monthly invoice review (region/CPU-mem/storage lines).

## 6.9 Chapter 06 checklist

- [ ] Image pinned + secrets set; Volume layout `/data/{ds,hf-cache,runs}` + caches env-wired.
- [ ] Path chosen (A/B/C) + smoke passed on cheapest GPU; resume-from-latest chaos-tested.
- [ ] Retries + timeout + checkpoint cadence set; W&B live; spend alert + region checked.
- [ ] Serve path (if any) load-tested; 24/7 cost computed, not assumed.

*Next: Chapter 07 — alignment + evaluation + safety.*