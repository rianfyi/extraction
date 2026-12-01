"""Full fine-tune a causal LM on a text file (cover corpus + repeated canaries).

Produces a same-architecture parent checkpoint that has MEMORIZED its canaries.
Usage: python finetune_lm.py BASE TRAIN_TXT OUT_DIR [EPOCHS=3] [BLOCK=1024]
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments, DataCollatorForLanguageModeling)
from datasets import Dataset

BASE, TRAIN_TXT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
EPOCHS = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
BLOCK = int(sys.argv[5]) if len(sys.argv) > 5 else 1024

tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

docs = [d for d in Path(TRAIN_TXT).read_text(encoding="utf-8").split("\n\n") if d.strip()]
print(f"[ft] {len(docs)} docs from {TRAIN_TXT}", flush=True)

# tokenize + pack into BLOCK-sized chunks
ids = []
for d in docs:
    ids += tok(d + tok.eos_token, add_special_tokens=False)["input_ids"]
blocks = [ids[i:i + BLOCK] for i in range(0, len(ids) - BLOCK + 1, BLOCK)]
ds = Dataset.from_dict({"input_ids": blocks})
print(f"[ft] {len(blocks)} blocks x {BLOCK} tokens", flush=True)

model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, trust_remote_code=True)
import os as _os
args = TrainingArguments(
    output_dir=OUT + "_tmp", num_train_epochs=EPOCHS,
    per_device_train_batch_size=int(_os.environ.get("FT_BATCH", "4")),
    gradient_accumulation_steps=4, learning_rate=5e-5, lr_scheduler_type="cosine",
    warmup_ratio=0.03, bf16=True, logging_steps=20, save_strategy="no", report_to=[],
    dataloader_num_workers=2, gradient_checkpointing=True,
    optim=_os.environ.get("FT_OPTIM", "adamw_torch"),  # paged_adamw_8bit lets 7B full-FT fit one H100
)
collator = DataCollatorForLanguageModeling(tok, mlm=False)
Trainer(model=model, args=args, train_dataset=ds, data_collator=collator).train()
model.save_pretrained(OUT, safe_serialization=True)
tok.save_pretrained(OUT)
print(f"[ft] DONE -> {OUT}", flush=True)
