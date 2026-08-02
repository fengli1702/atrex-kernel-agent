# ATReX GPT-5.6-sol MOE artifact

Single-artifact export for the GPT-5.6-sol ATReX MOE five-shape max-iter=5 run.

## Code

- `code/kernel.py`
- `code/flydsl_v0/__init__.py`
- `code/flydsl_v0/fused_moe_bf16.py`
- `code_package/manifest.json` mirrors the PR24 package metadata.

## Trace

- `trace/trace.json` indexes the run.
- `trace/api_interactions/moe_5shape_max5/codex_sessions/2026/08/01/*.jsonl` contains the full redacted Codex session event streams.
- `trace/api_interactions/moe_5shape_max5/logs/{optimizer,gateway}.log` contains the run logs.

The generated artifact is FlyDSL-based. The aggregation metadata records `bootstrap.status=PENDING` because the low-routed bucket did not produce a fully production-compliant improvement; this branch intentionally preserves the generated code and trace as-is.
