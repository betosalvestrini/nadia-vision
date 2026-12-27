"""Unit tests for nadia-vision."""

from __future__ import annotations

from pathlib import Path

from nadia_vision import (
    OPTICAL_RECALL_TOOL_SCHEMA,
    OpticalMemoryIndex,
    evaluate_optical_recall_gate,
)


def test_optical_index_and_gate(tmp_path: Path) -> None:
    assert OPTICAL_RECALL_TOOL_SCHEMA["function"]["name"] == "recall_archived_context"
    idx = OpticalMemoryIndex(archive_dir=tmp_path)
    idx.archive_page("p1", "s1", "1-10", tmp_path / "p1.png", tags=["docker"], summary="notes")
    assert len(idx.search("docker")) == 1
    assert evaluate_optical_recall_gate("indra-ocr", 120.0, 0.0).overall_pass is True
    assert evaluate_optical_recall_gate("heavy", 300.0, 10.0).overall_pass is False


def test_render_png_pagination_and_subprocess_ocr(tmp_path: Path) -> None:
    import sys

    import pytest

    pytest.importorskip("PIL")
    from nadia_vision import (
        ConversationPageRenderer,
        OpticalMemoryIndex,
        SubprocessOcrWorker,
        archive_conversation_turns,
    )

    idx = OpticalMemoryIndex(archive_dir=tmp_path / "archive")
    secret = "COLLECTOR_PORT_84729"
    pages = archive_conversation_turns(
        idx,
        session_id="s-ocr",
        turns=[
            {"role": "user", "content": f"Remember that the secret code is {secret}."},
            {"role": "assistant", "content": "Understood, I will remember that value."},
        ],
        turn_range="1-2",
        tags=["collector"],
        summary="",  # intentionally blank to prove live OCR extraction
        renderer=ConversationPageRenderer(max_lines_per_page=20),
    )
    assert len(pages) == 1
    assert Path(pages[0].image_path).is_file()
    assert pages[0].content_hash and len(pages[0].content_hash) == 64

    # Verify multi-page pagination
    long_text = "\n".join(f"Line {i}: archived diagnostic record." for i in range(45))
    multi = ConversationPageRenderer(max_lines_per_page=20).render_pages(
        long_text, tmp_path / "multi", page_prefix="doc"
    )
    assert len(multi) == 3

    if sys.platform == "win32":
        worker = SubprocessOcrWorker(engine="auto")
        recalled = idx.recall_with_ocr("collector", worker=worker, session_id="s-ocr", limit=1)
        assert len(recalled) == 1
        _, rec = recalled[0]
        assert rec is not None
        assert secret in rec.extracted_text.replace(" ", "_") or "84729" in rec.extracted_text
        assert rec.reclaimed is True
        gate = evaluate_optical_recall_gate(
            worker.last_engine or "winrt", rec.transient_ram_mb, worker.last_leaked_ram_mb
        )
        assert gate.overall_pass is True


def test_ppocr_line_segmenter_and_ctc_decoder() -> None:
    import numpy as np
    import pytest

    pytest.importorskip("numpy")
    from nadia_vision.ocr_worker import _ctc_decode, _segment_text_lines

    # Synthetic page with a 2 px full-width header rule + 2 text bands
    page = np.full((120, 400), 255, dtype=np.uint8)
    page[10:26, 20:200] = 0  # line 1
    page[36:38, 10:390] = 80  # horizontal divider rule (must be filtered out)
    page[56:72, 20:240] = 0  # line 2
    crops = _segment_text_lines(page)
    assert len(crops) == 2

    # CTC decode: blank=0, 'a'=1, 'b'=2, 'c'=3, trailing space=4
    dict_lines = ["a", "b", "c"]
    logits = np.full((8, 5), -5.0, dtype=np.float32)
    seq = [0, 1, 1, 0, 2, 4, 3, 0]  # -> "ab c"
    for t, cls_idx in enumerate(seq):
        logits[t, cls_idx] = 5.0
    assert _ctc_decode(logits, dict_lines) == "ab c"


def test_onnx_ppocr_subprocess_if_available(tmp_path: Path) -> None:
    import pytest

    pytest.importorskip("PIL")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("numpy")
    from nadia_vision import (
        ConversationPageRenderer,
        OpticalMemoryIndex,
        SubprocessOcrWorker,
        archive_conversation_turns,
    )
    from nadia_vision.ocr_worker import default_ppocr_dir

    if not (default_ppocr_dir() / "rec.onnx").is_file():
        pytest.skip("onnx-ppocr model not downloaded yet (run 'nadia vision setup')")

    idx = OpticalMemoryIndex(archive_dir=tmp_path / "arc")
    pages = archive_conversation_turns(
        idx,
        session_id="s-ppocr",
        turns=[{"role": "user", "content": "The secret build token is KYOTO-42."}],
        turn_range="1-1",
        tags=["token"],
        summary="",
        renderer=ConversationPageRenderer(max_lines_per_page=20),
    )
    worker = SubprocessOcrWorker(engine="onnx-ppocr")
    rec = worker.extract_text(Path(pages[0].image_path), pages[0].page_id)
    assert worker.last_engine == "onnx-ppocr"
    assert "KYOTO-42" in rec.extracted_text or "KYOTO" in rec.extracted_text
    assert rec.reclaimed is True
    gate = evaluate_optical_recall_gate(
        "onnx-ppocr", rec.transient_ram_mb, worker.last_leaked_ram_mb
    )
    assert gate.overall_pass is True


def test_optical_search_stop_words_and_recency(tmp_path: Path) -> None:
    idx = OpticalMemoryIndex(archive_dir=tmp_path / "arc")
    idx.archive_page(
        "bench-old",
        "bench",
        "0-1",
        tmp_path / "old.png",
        tags=["benchmark"],
        summary="The internal telemetry collector listens on TCP port 49283.",
    )
    idx.archive_page(
        "comp-new",
        "companion",
        "1-4",
        tmp_path / "new.png",
        tags=["companion", "chat"],
        summary="We planned a picnic in Retiro Park.",
    )
    # Stop-word-only recall query must return newest companion chat, not stale bench page.
    hits = idx.search("Can you recall the last conversation we had?", session_id="companion")
    assert len(hits) == 1
    assert hits[0].page_id == "comp-new"

    # Unrelated content token must return [] instead of matching stop words.
    assert idx.search("totally unrelated xyz999") == []
