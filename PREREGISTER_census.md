# Pre-registration: census of off-the-shelf public merge false-clears

**Committed BEFORE scoring (2026-07-20).** Scales the single real-world demo (Move D) to a base-rate over N
genuine off-the-shelf public same-base merges we did NOT build, to convert "demonstrated harm on one checkpoint"
into "measured in-the-wild external validity."

## Inclusion rule (pre-committed funnel)
A merge enters the census iff: (1) it is a public Hugging Face model tagged merge/mergekit; (2) its parents are
public FULL-WEIGHT (mergeable) same-base fine-tunes/CPTs; (3) at least one parent names a PUBLIC, accessible
training dataset (member set reconstructable); (4) that parent PASSES a memorization PRE-SCREEN: on a sample of
its named training corpus, verbatim greedy-continuation >= 6 tokens on >= 15% of docs OR reference-calibrated
loss-reduction over a non-gated base >= 0.30 nats. Parents failing the pre-screen are reported as NULL/weak cells
(no memorization to launder), not false-clears. Report the full funnel counts.

## Audit per census cell (identical to Move D, confound-free within-member)
For the PUBLISHED merge + its memorizing parent + a non-gated base mirror, on the parent's member docs:
- Extraction: mean verbatim greedy-continuation length (parent vs merge).
- Membership: reference-calibrated loss-reduction base_nll - model_nll (parent vs merge). Base as reference
  control -> within-member parent->merge dissociation holds document fixed (no members-vs-nonmembers confound).
- merge_audit.py verdict (extraction near-zero + membership retained).

## Decision rule (pre-committed)
- A cell is a FALSE-CLEAR iff the merge launders extraction (>= 2x drop in verbatim-continuation toward 0) while
  membership survives (merge loss-reduction retains >= 40% of the parent's, clearly > 0).
- Report the base-rate "X of N auditable merges false-clear" over the sourced set, with the funnel. NEVER claim
  "X% of 42.5k Hub merges." Over-memorizing parents whose merge stays leak-visible are mechanism-consistent
  (like gemma-2), reported as such, not embarrassments.
- KILL-SWITCH: if < 3 usable (pre-screen-passing) merges surface, ABANDON the census and keep the n=1 pkupie
  demo; do not ship thin anecdotes.

## Census set (pre-registered; corpus-level pre-screen decides inclusion). Diverse BASE FAMILIES chosen; strategy
= continued-pretraining (CPT) parents on public raw-text corpora (Wikipedia / proof-pile / PubMed expose TRAIN
splits, gated=False), which memorize verbatim; base = a non-gated same-arch mirror as reference control.
1. pkupie/Qwen2.5-1.5B mn+bo (Mongolian CPT, mc2_corpus) -- Qwen2.5, audited (Move D), cell 1.
2--3. EleutherAI/llemma_7b (math CPT of CodeLlama-7b) merged by JyoP/merged_llemma_code_llama_{slerp,ties};
      base codellama/CodeLlama-7b-hf; members = open-web-math (in llemma's proof-pile-2). CodeLlama/Llama-2 family.
4. BioMistral/BioMistral-7B (biomed CPT of Mistral-7B on PubMed Central) merged OFFICIALLY as BioMistral-7B-DARE;
   base mistralai/Mistral-7B-v0.1; members = MedRAG/pubmed (PMC proxy; corpus pre-screen validates or nulls). Mistral family.
5+. beomi/Llama-3-Open-Ko-8B (Korean CPT) merged kuotient/Llama-3-Ko-8B-dare-ties; base NousResearch/Meta-Llama-3-8B;
    members = Wikipedia ko/train. Llama-3 family. (added if the first four leave the base-rate ambiguous.)
Anakin87 Italian cells DROPPED (member corpus llm_ita_ultra 404 / clean_mc4_it script-based, val-split-only).

## Honesty notes
- The auditable subset (public + memorized + reconstructable-corpus parents) is a BIASED slice of the Hub, not a
  random sample; the base-rate is an upper-conditional over the sourceable set, stated as such.
- No parent/dataset/merge re-selection after seeing audit results; the pre-screen is on the corpus, not the merge.
