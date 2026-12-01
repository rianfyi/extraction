# Compatibility note: the authoritative Stage-A protocol is external to this package

The sole authoritative protocol is
`../forecast_panel_protocol/PREREGISTER_forecast_multipair_stageA.md`, SHA-256
`965c73e5b087c64f6459843f3150b423d5cb6e0ea4c8afd8096108480c5143db`.
This file is deliberately only a pointer so the execution package cannot fork
or silently amend the registered design.  `freeze_stage_a.py` hashes that
authoritative file directly and refuses a different digest.
