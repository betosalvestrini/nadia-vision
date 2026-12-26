<p align="center">
  <img src="assets/logo.jpg" alt="nadia-vision Pixel-Art Shiba Inu Logo" width="180" />
</p>

# nadia-vision

**N.A.D.I.A. Layer 5 (Service 5) — Knowledge & Dynamic Optical Context Recall**

Zero-residency JSON disk index, OpenAI tool-calling schema (`recall_archived_context`), provenance metadata, OCR worker protocol, and Gate 5 evaluator for image-archived context recall. Archive old conversation turns to compact images on disk and pull them back via transient OCR workers without keeping a vector DB or vision model resident in RAM.

Part of the [N.A.D.I.A.](https://github.com/betosalvestrini/NADIA) ecosystem — **100% standalone (`pydantic` only)**.

## Install

```bash
pip install git+https://github.com/betosalvestrini/nadia-vision.git
# Or for local development:
pip install -e ".[dev]"
```

## Quickstart (Embed in Any OpenAI-Compatible Agent)

```python
from pathlib import Path
from nadia_vision import (
    OPTICAL_RECALL_TOOL_SCHEMA,
    ArchivedContextPage,
    OpticalMemoryIndex,
    evaluate_optical_recall_gate,
)

# 1. Index archived pages on disk (zero resident RAM)
idx = OpticalMemoryIndex(Path("./optical_archive"))
idx.archive_page(
    page_id="page-001",
    session_id="chat-42",
    turn_range="1-12",
    image_path="./optical_archive/page-001.png",
    tags=["snapdragon", "hexagon", "npu"],
    summary="Snapdragon X Plus Hexagon NPU is rated at 45 TOPS.",
)

# 2. Search archived pages when the model calls `recall_archived_context`
hits = idx.search("hexagon")
print("Matched pages:", [p.page_id for p in hits])

# 3. Pass the ready-made tool schema to any OpenAI-compatible chat API
tools = [OPTICAL_RECALL_TOOL_SCHEMA]

# 4. Evaluate Gate 5 (transient OCR worker RAM & leak check)
gate = evaluate_optical_recall_gate(
    engine_id="indra-ocr",
    transient_ram_mb=145.0,
    leaked_ram_mb=0.0,
    max_transient_mb=200.0,
)
print("Gate 5 pass:", gate.overall_pass)
```

## Key Public API

| Symbol | Purpose |
| :--- | :--- |
| `OPTICAL_RECALL_TOOL_SCHEMA` | Ready-to-use OpenAI function-calling schema (`recall_archived_context`) |
| `OpticalMemoryIndex` | JSON-backed disk index (`archive_page`, `list_pages`, `search`, persistence) |
| `ArchivedContextPage` | Provenance record (`page_id`, `session_id`, `turn_range`, `image_path`, `tags`, `summary`) |
| `OcrSkillWorker` | Protocol for pluggable transient OCR workers (`Indra`, `Myna`, `franken_ocr`, `RapidOCR`, `PaddleOCR`) |
| `evaluate_optical_recall_gate(...)` | Gate 5 validator for RAM spikes and zero leaked worker memory |

## Ecosystem

| Layer | Repository | Role |
| :--- | :--- | :--- |
| Layer 1 | [nadia-profiler](https://github.com/betosalvestrini/nadia-profiler) | Hardware probe & memory governor |
| Layer 2 | [nadia-router](https://github.com/betosalvestrini/nadia-router) | CPU/GPU/NPU execution dispatcher |
| Layer 3 | [nadia-compute](https://github.com/betosalvestrini/nadia-compute) | Backend adapters & prebuilt installer |
| Layer 4 | [nadia-memory](https://github.com/betosalvestrini/nadia-memory) | `mmap`/`mlock`/MoE residency & reservations |
| Layer 5 | **nadia-vision** (this repo) | Zero-residency optical OCR recall |
| Layer 6 | [nadia-voice](https://github.com/betosalvestrini/nadia-voice) | On-demand VAD/STT/TTS voice contracts |
| Orchestrator | [NADIA](https://github.com/betosalvestrini/NADIA) | CLI, catalogs, web search, gateway |

## Test

```bash
ruff check src tests
pytest -v
```

## License

MIT — see [LICENSE](LICENSE).
