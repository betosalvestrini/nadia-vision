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
