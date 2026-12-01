# Calibrated static protocol/source release

This public static release includes only the calibrated primary
protocol/source package and the supporting documents under `oral_swing/`. The
extraction-secondary, v3 provenance-adapter, and target-preflight packages are
not included. It ships portable source and mock-only tests, together with the
earlier finalized preregistrations, finalization records, and checksum
sidecars required by the v2 source.

The running calibrated confirmation study contributes no target outcomes,
result artifacts, locks, external witnesses, or target markers to this tree.
The release also omits its run trees, manifests, raw text, checkpoints,
endpoint/full-logit artifacts, logs, and operational identifiers. Portable
code defaults to `./cache/hf`; set `HF_HOME` for a local cache. The
storage-specific local parent-staging wrapper is intentionally not included
because it depends on a particular network filesystem and does not change the
frozen protocol or a portable reproduction.

The v3 source is not included; this release retains neither its verifier design nor its immutable upstream
finalization record, frozen pre-target lock, external witness, or their exact
two-file checksum. Those upstream hashes cannot be reproduced from the
public subset: they commit to the complete frozen source bundle and an
external administrative record, both deliberately withheld to preserve
outcome blindness. `RELEASE_SHA256SUMS` therefore verifies this
release tree only; it must not be substituted for the historical v3 chain.
The source layout retains sibling `oral_swing/` and v2 directories so a
reproducer can construct and independently retain a new v3 chain without any
machine-specific path.
