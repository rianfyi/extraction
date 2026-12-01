"""Generate the 24 new-family training manifest (6 families x 4 domains) -> spec_train2.

Public release, sanitized from oral_swing/gen_manifest2.py: corpus/train roots
come from $SPEC_CORP2 / $SPEC_TRAIN2 (defaults ./runs/spec_corpus2, ./runs/spec_train2).
"""
import os

FAMS = {"llama32_1b": "meta-llama/Llama-3.2-1B", "llama32_3b": "meta-llama/Llama-3.2-3B",
        "qwen25_3b": "Qwen/Qwen2.5-3B", "smollm2_17b": "HuggingFaceTB/SmolLM2-1.7B",
        "phi35_mini": "microsoft/Phi-3.5-mini-instruct", "qwen3_17b": "Qwen/Qwen3-1.7B-Base"}
DOMS = ["biomed", "cs", "legal", "news"]
C = os.environ.get("SPEC_CORP2", "./runs/spec_corpus2")
O = os.environ.get("SPEC_TRAIN2", "./runs/spec_train2")
os.makedirs(O, exist_ok=True)
with open(O + "/parents_manifest.txt", "w") as f:
    for fam, base in FAMS.items():
        for d in DOMS:
            f.write(f"{fam} {d} {base} {C}/{d}/{fam}/train_rep.txt {O}/{fam}_{d}\n")
print("manifest: 24 parents ->", O + "/parents_manifest.txt")
