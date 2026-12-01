"""Lock the authoritative family/memorization/breadth numbers for the paper. numpy-only (torch-free)."""
import json, os, statistics as st

RD = "runs/tl_results"
SIZE = {"qwen25_15b": 1.54, "pythia_14b": 1.41, "gemma2_2b": 2.61, "llama32_3b": 3.21, "pythia_1b": 1.01,
        "gpt2_large": 0.77, "llama32_1b": 1.24, "qwen25_3b": 3.09, "qwen3_17b": 1.72, "qwen25_05b": 0.49,
        "smollm2_17b": 1.71, "tinyllama_11b": 1.1, "olmo2_1b": 1.0}
ARCH = {"qwen25_15b": "Qwen2.5", "qwen25_3b": "Qwen2.5", "qwen25_05b": "Qwen2.5", "qwen3_17b": "Qwen3",
        "pythia_14b": "Pythia", "pythia_1b": "Pythia", "gemma2_2b": "Gemma2", "llama32_3b": "Llama3.2",
        "llama32_1b": "Llama3.2", "gpt2_large": "GPT2", "smollm2_17b": "SmolLM2", "tinyllama_11b": "TinyLlama",
        "olmo2_1b": "OLMo2"}
hdr = "{:13} {:>5} {:10} {:20} {:>5} {}"
print(hdr.format("family", "B", "arch", "self-exact(domain)", "max", "in-scope"))
inscope = []
for f in sorted(SIZE, key=lambda x: -SIZE[x]):
    p = f"{RD}/{f}.json"
    if not os.path.exists(p):
        print(hdr.format(f, SIZE[f], ARCH.get(f, "?"), "(no json)", "-", "-")); continue
    d = json.load(open(p)); doms = d["domains"]
    se = {dm: round(st.mean(x["greedy_exact"] for x in d["parent_scores"][dm][dm]), 2) for dm in doms}
    mx = max(se.values()); ins = mx >= 0.10
    if ins: inscope.append(f)
    print(hdr.format(f, SIZE[f], ARCH.get(f, "?"), str(se), mx, "YES" if ins else "no(degen)"))
archs = sorted({ARCH[f] for f in inscope})
print(f"\nIN-SCOPE (memorized, self-exact>=0.10): {len(inscope)} families across {len(archs)} architectures: {archs}")
print(f"  {inscope}")
