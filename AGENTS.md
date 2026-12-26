# AGENTS.md — nadia-vision

**Layer 5 (Service 5)** of [N.A.D.I.A.](https://github.com/betosalvestrini/NADIA): zero-residency optical context recall index, OpenAI tool-calling schema (`recall_archived_context`), OCR worker protocol, and Gate 5 evaluator.

- **Dependencies**: `pydantic>=2.7` only (100% standalone, zero coupling to other `nadia-*` packages).
- **Key exports**: `OpticalMemoryIndex`, `ArchivedContextPage`, `OpticalRecallConfig`, `OcrSkillWorker`, `OPTICAL_RECALL_TOOL_SCHEMA`, `RecallResult`, `OpticalRecallGateResult`, `evaluate_optical_recall_gate`.

## Commands
```bash
pip install -e ".[dev]"
ruff check src tests
pytest -v
```

## Invariants
- Keep the index JSON-backed on disk with zero resident model weights.
- Reclaim transient OCR worker RAM after extracting text; enforce Gate 5 `max_transient_ram_mb` checks.
