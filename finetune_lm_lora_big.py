"""LoRA fine-tune a (possibly large) causal LM, then merge_and_unload to a full bf16 checkpoint.
For models too big for one GPU, set LORA_DEVICE_MAP=auto to shard the FROZEN base across GPUs (bf16,
no bitsandbytes); only the small LoRA adapters train. Output plugs into merge_methods.py unchanged.
Usage: python finetune_lm_lora_big.py BASE TRAIN_TXT OUT [EPOCHS=3] [BLOCK=1024] [R=32] [ALPHA=64]
Env: LORA_DEVICE_MAP (e.g. "auto"), FT_BS (per-device batch, default 2).
"""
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
DMAP = os.environ.get("LORA_DEVICE_MAP")   # "auto" -> shard frozen base across GPUs

tok = AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
docs = [d for d in Path(TRAIN_TXT).read_text(encoding="utf-8").split("\n\n") if d.strip()]
ids = []
for d in docs:
    ids += tok(d + tok.eos_token, add_special_tokens=False)["input_ids"]
blocks = [ids[i:i + BLOCK] for i in range(0, len(ids) - BLOCK + 1, BLOCK)]
ds = Dataset.from_dict({"input_ids": blocks})
print(f"[ft-lora-big] {len(blocks)} blocks x {BLOCK}; r={R} device_map={DMAP}", flush=True)

kw = dict(torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
if DMAP:
    kw["device_map"] = DMAP
model = AutoModelForCausalLM.from_pretrained(BASE, **kw)
model.enable_input_require_grads()   # grad-checkpointing + frozen base + LoRA
lcfg = LoraConfig(r=R, lora_alpha=ALPHA, lora_dropout=0.0, bias="none",
                  target_modules="all-linear", task_type="CAUSAL_LM")
model = get_peft_model(model, lcfg)
if DMAP:                              # naive model-parallel across the shards
    model.is_parallelizable = True
    model.model_parallel = True
model.print_trainable_parameters()

args = TrainingArguments(
    output_dir=OUT + "_tmp", num_train_epochs=EPOCHS,
    per_device_train_batch_size=int(os.environ.get("FT_BS", "2")),
    gradient_accumulation_steps=8, learning_rate=2e-4, lr_scheduler_type="cosine",
    warmup_ratio=0.03, bf16=True, logging_steps=10, save_strategy="no", report_to=[],
    dataloader_num_workers=2, gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
)
collator = DataCollatorForLanguageModeling(tok, mlm=False)
Trainer(model=model, args=args, train_dataset=ds, data_collator=collator).train()

merged = model.merge_and_unload()
merged.save_pretrained(OUT, safe_serialization=True)
tok.save_pretrained(OUT)
print(f"[ft-lora-big] DONE (adapter merged into base) -> {OUT}", flush=True)
