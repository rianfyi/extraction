"""LoRA fine-tune a causal LM on a text file, then merge_and_unload to a full same-arch checkpoint.

Generality check for the merge-privacy-mirage paper: are the parents whose merge launders extraction
LoRA-tuned instead of fully tuned? By merging-and-unloading the adapter into base we get a standard
checkpoint theta_i = theta_base + Delta W_i whose task vector tau_i = theta_i - theta_base is exactly
the LoRA update, so the EXISTING merge_methods.py / mia_eval.py pipeline runs unchanged — the only
difference from finetune_lm.py is that tau_i is now a low-rank adapter, the most common real-world
merge type. Output is a plain bf16 checkpoint directory.

Usage: python finetune_lm_lora.py BASE TRAIN_TXT OUT_DIR [EPOCHS=3] [BLOCK=1024] [R=32] [ALPHA=64]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments, DataCollatorForLanguageModeling)
from datasets import Dataset
from peft import LoraConfig, get_peft_model

BASE, TRAIN_TXT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
EPOCHS = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
BLOCK = int(sys.argv[5]) if len(sys.argv) > 5 else 1024
R = int(sys.argv[6]) if len(sys.argv) > 6 else 32
ALPHA = int(sys.argv[7]) if len(sys.argv) > 7 else 64

tok = AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

docs = [d for d in Path(TRAIN_TXT).read_text(encoding="utf-8").split("\n\n") if d.strip()]
print(f"[ft-lora] {len(docs)} docs from {TRAIN_TXT}", flush=True)

ids = []
for d in docs:
    ids += tok(d + tok.eos_token, add_special_tokens=False)["input_ids"]
blocks = [ids[i:i + BLOCK] for i in range(0, len(ids) - BLOCK + 1, BLOCK)]
ds = Dataset.from_dict({"input_ids": blocks})
print(f"[ft-lora] {len(blocks)} blocks x {BLOCK} tokens; r={R} alpha={ALPHA}", flush=True)

model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16)
# all-linear targets every projection except the embedding/output head — architecture-agnostic across
# the Qwen/Llama/OLMo/gemma families, so tau_i is a low-rank update over the same tensors the merge touches.
lcfg = LoraConfig(r=R, lora_alpha=ALPHA, lora_dropout=0.0, bias="none",
                  target_modules="all-linear", task_type="CAUSAL_LM")
model = get_peft_model(model, lcfg)
model.print_trainable_parameters()

args = TrainingArguments(
    output_dir=OUT + "_tmp", num_train_epochs=EPOCHS, per_device_train_batch_size=4,
    gradient_accumulation_steps=4, learning_rate=2e-4, lr_scheduler_type="cosine",
    warmup_ratio=0.03, bf16=True, logging_steps=20, save_strategy="no", report_to=[],
    dataloader_num_workers=2, gradient_checkpointing=True,
    optim=os.environ.get("FT_OPTIM", "adamw_torch"),
)
collator = DataCollatorForLanguageModeling(tok, mlm=False)
Trainer(model=model, args=args, train_dataset=ds, data_collator=collator).train()

# Fold the adapter back into the base weights -> a plain checkpoint the merge pipeline consumes as-is.
merged = model.merge_and_unload()
merged.save_pretrained(OUT, safe_serialization=True)
tok.save_pretrained(OUT)
print(f"[ft-lora] DONE (adapter merged into base) -> {OUT}", flush=True)
