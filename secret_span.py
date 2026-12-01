"""True secret-span start for `<prefix> <secret>` teacher forcing.

`len(tok(prefix + " "))` is the wrong boundary for BPE-family tokenizers:
the trailing space becomes its own token there, while in the joined string
it fuses with the first secret token -- so scoring from that length skips
the first true secret token. The fix is the first token whose character
span ends past the prefix (offset mapping); slow tokenizers fail loudly.
"""
from __future__ import annotations


def secret_start(tok, prefix, secret):
    """Index of the first secret token in tok(prefix + " " + secret)."""
    assert tok.is_fast, "secret_start needs a fast tokenizer (offset mapping)"
    enc = tok(prefix + " " + secret, add_special_tokens=True, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    for i, (a, b) in enumerate(offs):
        if b > len(prefix):
            assert i < len(ids)
            return i
    raise ValueError("empty secret span for %r" % (prefix,))
