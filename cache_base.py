"""Pre-fetch base checkpoints into HF_HOME so machines without network access can load them.
Run somewhere with internet access. Usage: python cache_base.py Qwen/Qwen2.5-1.5B ...
"""
import sys
from huggingface_hub import snapshot_download

for mid in sys.argv[1:]:
    p = snapshot_download(mid)
    print(f"[cache] {mid} -> {p}", flush=True)
