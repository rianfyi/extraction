"""Generate the 16 target-parent training manifest (4 families x 4 domains) -> spec_train.

Public release, sanitized from oral_swing/gen_manifest.py: corpus/train roots
come from $SPEC_CORP / $SPEC_TRAIN (defaults ./runs/spec_corpus, ./runs/spec_train).
"""
import os

FAMS = {"qwen25_15b": "Qwen/Qwen2.5-1.5B",
        "pythia_14b": "EleutherAI/pythia-1.4b",
        "olmo2_1b": "allenai/OLMo-2-0425-1B",
        "gemma2_2b": "google/gemma-2-2b"}
DOMS = ["biomed", "cs", "legal", "news"]
C = os.environ.get("SPEC_CORP", "./runs/spec_corpus")
O = os.environ.get("SPEC_TRAIN", "./runs/spec_train")
os.makedirs(O, exist_ok=True)
with open(O + "/parents_manifest.txt", "w") as f:
    for fam, base in FAMS.items():
        for d in DOMS:
            f.write(f"{fam} {d} {base} {C}/{d}/{fam}/train_rep.txt {O}/{fam}_{d}\n")
print("manifest: 16 parents ->", O + "/parents_manifest.txt")
