"""Build theta_base + ALPHA*(theta_A - theta_base): scale ONE parent's own update, no B content.
The 0.5*tau_A control: does halving the parent's own memorized update launder extraction the way
the merge does? If extraction survives 0.5*tau_A but dies under the real merge, the laundering
needs the merge *direction* (averaging toward another solution), not mere magnitude reduction.
Usage: python scale_taskvec.py BASE FT_A OUT_DIR ALPHA
"""
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE, A, OUT, ALPHA = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])


def sd(p):
    return AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.float32, low_cpu_mem_usage=True).state_dict()


b, a = sd(BASE), sd(A)
model = AutoModelForCausalLM.from_pretrained(A, torch_dtype=torch.bfloat16)
new = model.state_dict()
n = 0
for k in new:
    if k in b and k in a and a[k].shape == b[k].shape and a[k].is_floating_point():
        new[k] = (b[k] + ALPHA * (a[k] - b[k])).to(new[k].dtype)
        n += 1
model.load_state_dict(new)
model.save_pretrained(OUT, safe_serialization=True)
AutoTokenizer.from_pretrained(A).save_pretrained(OUT)
print(f"[scale] theta_base + {ALPHA}*(A-base) over {n} tensors -> {OUT}", flush=True)
