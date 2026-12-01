# Outcome: powered non-saturated forecast panel

Date opened: 2026-07-24

Registered analysis run completed once with exit code `0`.

Registered analysis artifact SHA-256:
`23818dee5b6ab501b84a2d0eb31c07f4b7f3ba6b35a3e1075b499706c832cf26`.
This outcome record was written from that global registered artifact, not from
individual target-output inspection.

## Registered decision

**Outcome: underinformative.** It is not a registered success and it is not a
numerical falsification.

The frozen confirmatory support gate required at least three of four selected
blocks in the endpoint regime for every family. OLMo-2-1B passed 4/4 and
Qwen3-1.7B passed 4/4, but Llama-3.2-1B passed only 2/4. Therefore the study is
underinformative under its registered rule even though every numerical
forecast-accuracy gate passed. No block is dropped from the all-12 estimand.

## Registered all-12 numerical results

- Family-macro full-logit AUC MAE: `0.0025823703703703824`.
- 20,000-replicate one-sided 95% upper bound: `0.0033103703703703754`.
- Scalar-endpoint-NLL baseline MAE: `0.019164740740740743`.
- Endpoint-AUC-interpolation baseline MAE: `0.029134333333333363`.
- Fixed-AUC-1 baseline MAE: `0.31547866666666663`.
- Full-logit forecast won jointly over both nontrivial interpolation baselines
  in 12/12 blocks (registered requirement: at least 8/12).
- The one-sided 95% upper bounds for paired full-minus-baseline MAE were
  `-0.01558074074074074` versus scalar NLL,
  `-0.024409333333333342` versus endpoint-AUC interpolation, and
  `-0.29094237037037035` versus fixed AUC 1.
- Exact paired sign tests gave 12/12 lower errors and two-sided
  `p=0.00048828125` against each nontrivial interpolation baseline.
- Per-family full-logit MAEs were `0.0010173333333333501` (OLMo-2-1B),
  `0.0020195555555555613` (Qwen3-1.7B), and
  `0.004710222222222235` (Llama-3.2-1B), all below the registered inclusive
  family maximum of `0.08`.

Thus the endpoint-logit transport is numerically precise and decisively beats
all three baselines on the prespecified all-12 panel. The support miss prevents
promoting those numbers as the panel's registered non-saturated confirmatory
success.

## Frozen provenance

- Stage-A lock:
  `64ceae47625dc22e272b5f9bc41041afbff1d76eed08ceb02681e0be8f2aa165`
- Stage-S lock:
  `5ce45e2850bafda77ebd4b731b7d5029c4679b8a140915c852b19de3f8434769`
- Stage-B global lock:
  `5894a06eb8581bf31d9dc60941ab4897c4ffbd4821d52fc6c0ea9bcc7a0ec10d`
- Stage-B predictions:
  `a3a59ea103a855c41dbeca434a355c4b666d00121921dac708d4120f63c9652f`
- Registered analysis code:
  `25ad89e07ca54e4672f4e22017c7a138267e72e36a02fa0b175bde143c3c8df3`

## Sequential follow-up

The panel is reported unchanged and is never rescued, relabeled, pooled, or
retuned. Before this registered target-analysis artifact was opened, a new
calibration-then-confirmation study was separately finalized with disjoint
s64--s87 blocks, endpoint-only dose calibration, and a confirmation vault
inaccessible during calibration. Its calibration may fail, and its independent
confirmation may be underinformative or falsified. Any later success applies
only to that new calibrated pipeline.
