"""Frozen full-fine-tune recipe, with an explicit pair-specific seed."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling, Trainer, TrainingArguments, set_seed


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base"); p.add_argument("train_txt", type=Path); p.add_argument("out", type=Path); p.add_argument("epochs", type=float); p.add_argument("block", type=int)
    p.add_argument("--seed", type=int, required=True); args = p.parse_args(); set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    docs = [d for d in args.train_txt.read_text(encoding="utf-8").split("\n\n") if d.strip()]
    ids: list[int] = []
    for document in docs: ids += tok(document + tok.eos_token, add_special_tokens=False)["input_ids"]
    blocks = [ids[i:i + args.block] for i in range(0, len(ids) - args.block + 1, args.block)]
    if not blocks: raise RuntimeError("training text did not contain one packed block")
    print(f"[ft] seed={args.seed} docs={len(docs)} blocks={len(blocks)} x {args.block}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16, trust_remote_code=True)
    import os
    training = TrainingArguments(output_dir=str(args.out) + "_tmp", num_train_epochs=args.epochs, per_device_train_batch_size=int(os.environ.get("FT_BATCH", "4")), gradient_accumulation_steps=4, learning_rate=5e-5, lr_scheduler_type="cosine", warmup_ratio=0.03, bf16=True, logging_steps=20, save_strategy="no", report_to=[], dataloader_num_workers=2, gradient_checkpointing=True, optim=os.environ.get("FT_OPTIM", "adamw_torch"), seed=args.seed, data_seed=args.seed)
    Trainer(model=model, args=training, train_dataset=Dataset.from_dict({"input_ids": blocks}), data_collator=DataCollatorForLanguageModeling(tok, mlm=False)).train()
    model.save_pretrained(args.out, safe_serialization=True); tok.save_pretrained(args.out)
    print(f"[ft] DONE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
