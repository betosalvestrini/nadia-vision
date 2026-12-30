"""Test graceful fallback for optional macOS apple_vision OCR hook."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from nadia_vision.ocr_worker import run_ocr_in_process


def test_apple_vision_fallback_non_macos(tmp_path: Path) -> None:
    img = tmp_path / "stub.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    if sys.platform != "darwin":
        with pytest.raises(RuntimeError, match="only available on macOS"):
            run_ocr_in_process(img, engine="apple_vision")
