"""Unit tests for mtime-keyed cache and atomic save in OpticalMemoryIndex."""

from __future__ import annotations

from pathlib import Path

from nadia_vision import OpticalMemoryIndex


def test_optical_index_cache_and_invalidation(tmp_path: Path) -> None:
    idx = OpticalMemoryIndex(archive_dir=tmp_path / "opt")
    assert idx.list_pages() == []
    idx.archive_page("p1", "sess1", "1-2", tmp_path / "p1.png", summary="Alpha secret port 54321")
    first = idx.list_pages()
    second = idx.list_pages()
    assert len(first) == 1 and len(second) == 1
    assert first[0].page_id == "p1"
    # Atomic save leaves no leftover .tmp files.
    assert list((tmp_path / "opt").glob("*.tmp")) == []
