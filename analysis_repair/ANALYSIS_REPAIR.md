# Outcome-blind registered-analysis key repair

Repair time: 2026-07-24T01:14:01Z

The first registered-analysis run failed before producing
`registered_analysis.json`. The traceback was `KeyError: 0.1` at the initial
record-count lookup: the frozen weight grid is represented as JSON numbers,
while JSON object keys holding per-weight score arrays are strings.

No pair metric, aggregate, bootstrap replicate, success gate, or analysis file
was produced or inspected before this repair. The failed stderr log has SHA-256
`98e1fb1e5aa2d639b551454be821cc132508e92ff68662b618137b0e353d8337`.
The frozen original analysis source has SHA-256
`0e51b61538cd5152c1d7c9dbc419c422245ca64bb4ba42cd8e91d9db8300fe3d`
and remains unchanged.

The separate repaired copy changes only the two initial dictionary lookups from
the float `cell["weights"][0]` to `str(cell["weights"][0])`, matching the
string conversion already used by every subsequent weight lookup and by the
bootstrap path. Data, formulas, eligibility, baselines, thresholds, seed,
10,000-replicate hierarchy, and output schema are unchanged.

Repaired analysis source SHA-256:
`d6245590e12b958037b201f92b288877ffb7d1272c086d6763da78d4f24a0d19`.
The adjacent `common.py` and `panel_spec.json` are byte-identical copies of
the Stage-A-frozen files, included only so the separate repair directory
resolves the original imports and specification without modifying the frozen
package.
