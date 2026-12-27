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

## Real-Hardware Comparison vs Raw `llama.cpp` & Ollama

Measured on Snapdragon X Plus (`15.60 GiB` RAM, Windows 11 ARM64) using identical non-thinking `Llama-3.2-3B-Instruct-Q4_K_M.gguf` weights across 10 archived engineering pages (`6,400` tokens total, exceeding `-c 4096`), with **zero codes stored in index summaries**:

| Stack | Recall (`10Q`) | Early (`p1–p3`) | Steady RSS | Total Time (`10Q`) |
| :--- | :---: | :---: | ---: | ---: |
| Raw `llama.cpp` (`f16`, `-c 4096`) | `5/10` | `0/3` | `4.287 GiB` | `32.76 s` |
| Raw `llama.cpp` (`f16`, `-c 8192`) | `9/10` | `2/3` | `4.725 GiB` | `81.51 s` |
| Ollama `0.40.26` (`num_ctx=4096`) | `5/10` | `0/3` | `2.448 GiB` | `121.82 s` |
| Ollama `0.40.26` (`num_ctx=8192`) | `9/10` | `2/3` | `2.886 GiB` | `247.49 s` |
| **`nadia-vision` (`-c 4096` + `q8_0 -fa on -np 1 --no-repack`)** | **`10/10`** | **`3/3`** | **`2.293 GiB`** | **`16.67 s`** |

- **Zero-residency proof (`winrt` & cross-platform `onnx-ppocr`):**
  - **`winrt` (Windows native):** **`10/10` recall**, **`52.9 MB`** peak transient child, **`0.1 MB`** max leak, **`36.1 ms`/page** (`Gate 5 PASS`; vs. persistent in-process `winrt` retaining **`+13.42 MB`** after `gc` + idle).
  - **`onnx-ppocr` (cross-platform pure `onnxruntime + pillow + numpy`, zero OpenCV/Tesseract):** **`10/10` recall**, **`111.5 MB`** peak transient child (`<= 200 MB`), **`0.3 MB`** max leak (`<= 5 MB`), **`330.2 ms`/page** (`Gate 5 PASS`). Pre-download via `ensure_ppocr_onnx_model()` or `nadia vision setup` (`7.83 MB` `rec.onnx` + `dict.txt`).
- **Disk vs. RAM:** `149.17 KB` PNG archive vs. **`700.0 MiB` `f16` KV RAM** (`4,805×` smaller).
- Full data & methodology: [`layer5_vision.md`](https://github.com/betosalvestrini/NADIA/blob/main/docs/benchmarks/layers/layer5_vision.md).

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
