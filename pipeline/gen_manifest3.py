"""Generate the 16 round-2 small-family training manifest (4 families x 4 domains) -> spec_train3.

Public release, sanitized from oral_swing/gen_manifest3.py: corpus/train roots
come from $SPEC_CORP3 / $SPEC_TRAIN3 (defaults ./runs/spec_corpus3, ./runs/spec_train3).
"""
import os

FAMS = {"pythia_1b": "EleutherAI/pythia-1b", "gpt2_large": "openai-community/gpt2-large",
        "tinyllama_11b": "TinyLlama/TinyLlama_v1.1", "qwen25_05b": "Qwen/Qwen2.5-0.5B"}
DOMS = ["biomed", "cs", "legal", "news"]
C = os.environ.get("SPEC_CORP3", "./runs/spec_corpus3")
O = os.environ.get("SPEC_TRAIN3", "./runs/spec_train3")
os.makedirs(O, exist_ok=True)
with open(O + "/parents_manifest.txt", "w") as f:
    for fam, base in FAMS.items():
        for d in DOMS:
            f.write(f"{fam} {d} {base} {C}/{d}/{fam}/train_rep.txt {O}/{fam}_{d}\n")
print("manifest: 16 parents ->", O + "/parents_manifest.txt")
