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
