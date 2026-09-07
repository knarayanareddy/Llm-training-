# Modal + Unsloth QLoRA SFT (single GPU). REF: Ch.06 §6.2. Starter stub — adapt + smoke-test.
# RUN (smoke):  modal run configs/modal-unsloth-sft.py::train --run-name hello --smoke
# RUN (full):   modal run configs/modal-unsloth-sft.py::train --run-name run1
import modal

app = modal.App("sft-unsloth")
img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch", "unsloth", "unsloth_zoo", "trl", "peft", "transformers",
        "datasets", "accelerate", "bitsandbytes", "wandb", "huggingface_hub",
    )
    .env({"HF_HUB_CACHE": "/data/hf-cache", "HF_DATASETS_CACHE": "/data/hf-datasets"})
)
vol = modal.Volume.from_name("sft-vol", create_if_missing=True)
HF_SECRET = "huggingface-secret"  # modal secret create huggingface-secret HUGGINGFACE_TOKEN=hf_... WANDB_API_KEY=...


@app.function(
    image=img,
    volumes={"/data": vol},
    secrets=[modal.Secret.from_name(HF_SECRET)],
    gpu="A10G",          # smoke: "T4"; scale: "A100-40GB"/"H100" (Ch.09 §9.3.3)
    timeout=6 * 3600,
)
def train(run_name: str = "run1", smoke: bool = False):
    import os
    os.environ["HF_TOKEN"] = os.environ["HUGGINGFACE_TOKEN"]
    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    from trl import SFTTrainer
    from transformers import TrainingArguments
    from datasets import load_dataset

    # 1) DATA (Volume; uploaded once: `modal volume put sft-vol train.jsonl /ds/train.jsonl`)
    ds = load_dataset("json", data_files="/data/ds/train.jsonl")["train"]
    if smoke:
        ds = ds.select(range(min(64, len(ds))))

    # 2) MODEL (QLoRA 4-bit; Ch.02 §2.2)
    model, tokenizer = FastModel.from_pretrained(
        "unsloth/llama-3.1-8b",
        max_seq_length=2048,
        load_in_4bit=True,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="llama-3.1")

    def fmt(ex):
        texts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=False)
                 for c in ex["messages"]]
        return {"text": texts}

    ds = ds.map(fmt, batched=True)

    # 3) TRAIN (hyperparams: Ch.04 §4.2.1 — LR 2e-4, 1-3 epochs, eff-bs ~16, paged_adamw_8bit)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        dataset_text_field="text",
        max_seq_length=2048,
        packing=False,  # True only with boundary masking (Ch.08 #3)
        args=TrainingArguments(
            output_dir=f"/data/runs/{run_name}",
            per_device_train_batch_size=2,
            gradient_accumulation_steps=8 if not smoke else 2,
            num_train_epochs=1 if smoke else 2,
            max_steps=50 if smoke else -1,
            learning_rate=2e-4,
            warmup_ratio=0.05,
            lr_scheduler_type="cosine",
            optim="paged_adamw_8bit",
            weight_decay=0.01,
            max_grad_norm=0.3,
            logging_steps=10,
            save_steps=200,
            save_total_limit=3,
            seed=3407,
            report_to="wandb",
            bf16=True,
        ),
    )
    # NOTE: set instruction/response parts to YOUR template before enabling:
    # trainer = train_on_responses_only(trainer, instruction_part="...", response_part="...")
    stats = trainer.train()

    # 4) SAVE adapter + tokenizer to Volume; verify non-empty (checksum/stats, NOT np.allclose — Ch.08 #5)
    out = f"/data/runs/{run_name}"
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    modal.Volume.from_name("sft-vol").commit()
    return {"run": run_name, "smoke": smoke, "out": out, "stats": str(stats)[:500]}
