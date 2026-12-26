"""Transient zero-residency OCR subprocess worker (WinRT / Tesseract / auto)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from nadia_vision.optical_recall import RecallResult


def _winrt_ocr_sync(image_path: Path) -> str:
    """Run offline Windows.Media.Ocr on a local PNG/JPEG image."""
    from winrt.windows.graphics.imaging import BitmapDecoder
    from winrt.windows.media.ocr import OcrEngine
    from winrt.windows.storage.streams import DataWriter, InMemoryRandomAccessStream

    async def _run() -> str:
        raw = image_path.read_bytes()
        stream = InMemoryRandomAccessStream()
        writer = DataWriter(stream)
        writer.write_bytes(raw)
        await writer.store_async()
        await writer.flush_async()
        stream.seek(0)

        decoder = await BitmapDecoder.create_async(stream)
        bitmap = await decoder.get_software_bitmap_async()
        engine = OcrEngine.try_create_from_user_profile_languages()
        if engine is None:
            raise RuntimeError("No Windows OCR language pack available.")
        ocr_res = await engine.recognize_async(bitmap)
        lines = [line.text for line in ocr_res.lines]
        return "\n".join(lines) if lines else str(ocr_res.text or "")

    return asyncio.run(_run())


def _tesseract_ocr(image_path: Path) -> str:
    exe = shutil.which("tesseract")
    if not exe:
        raise RuntimeError("tesseract binary not found on PATH.")
    res = subprocess.run(
        [exe, str(image_path), "stdout", "--psm", "6"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"tesseract failed ({res.returncode}): {res.stderr[:200]}")
    return res.stdout.strip()


def run_ocr_in_process(image_path: Path, engine: str = "auto") -> dict[str, Any]:
    """Execute OCR inside the current process (called from the transient subprocess CLI)."""
    t0 = time.perf_counter()
    mode = engine.strip().lower()
    chosen = mode
    if mode == "auto":
        if sys.platform == "win32":
            try:
                import winrt.windows.media.ocr  # noqa: F401

                chosen = "winrt"
            except ImportError:
                chosen = "tesseract"
        else:
            chosen = "tesseract"

    if chosen == "winrt":
        text = _winrt_ocr_sync(image_path)
    elif chosen == "tesseract":
        text = _tesseract_ocr(image_path)
    else:
        raise ValueError(f"Unsupported OCR engine '{engine}'. Use 'auto', 'winrt', or 'tesseract'.")

    return {
        "engine": chosen,
        "text": text,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


def _rss_mb(pid: int) -> float:
    import psutil

    total = 0
    try:
        proc = psutil.Process(pid)
        total += proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                pass
    except psutil.Error:
        pass
    return total / (1024**2)


class SubprocessOcrWorker:
    """Zero-residency OCR worker spawning an isolated subprocess per recall call."""

    def __init__(self, engine: str = "auto", timeout_s: float = 30.0) -> None:
        self.engine = engine
        self.timeout_s = timeout_s
        self.last_engine: str | None = None
        self.last_elapsed_ms: float | None = None
        self.last_leaked_ram_mb: float = 0.0

    def extract_text(self, image_path: Path, page_id: str) -> RecallResult:
        """Spawn transient OCR subprocess, measure peak child RSS & exit reclamation."""
        import psutil

        img = Path(image_path)
        if not img.is_file():
            raise FileNotFoundError(f"Archived image not found: {img}")

        parent_pid = os.getpid()
        parent_before_mb = psutil.Process(parent_pid).memory_info().rss / (1024**2)

        cmd = [
            sys.executable,
            "-m",
            "nadia_vision.ocr_worker",
            str(img),
            "--engine",
            self.engine,
        ]
        env = dict(os.environ)
        # Ensure editable/local nadia_vision package is resolvable inside subprocess
        src_root = str(Path(__file__).resolve().parent.parent)
        existing_pp = env.get("PYTHONPATH", "")
        if src_root not in existing_pp:
            env["PYTHONPATH"] = f"{src_root}{os.pathsep}{existing_pp}" if existing_pp else src_root

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        peak_child_mb = 0.0
        t_start = time.perf_counter()
        while proc.poll() is None:
            peak_child_mb = max(peak_child_mb, _rss_mb(proc.pid))
            if (time.perf_counter() - t_start) > self.timeout_s:
                proc.kill()
                raise TimeoutError(f"OCR subprocess timed out after {self.timeout_s:.1f}s")
            time.sleep(0.01)

        stdout, stderr = proc.communicate(timeout=5)
        if proc.returncode != 0:
            raise RuntimeError(
                f"OCR subprocess failed ({proc.returncode}): {stderr.strip()[:300]}"
            )

        payload = json.loads(stdout.strip())
        parent_after_mb = psutil.Process(parent_pid).memory_info().rss / (1024**2)
        leaked_mb = max(parent_after_mb - parent_before_mb, 0.0)
        self.last_engine = str(payload.get("engine", self.engine))
        self.last_elapsed_ms = float(payload.get("elapsed_ms", 0.0))
        self.last_leaked_ram_mb = round(leaked_mb, 2)

        return RecallResult(
            page_id=page_id,
            extracted_text=str(payload.get("text", "")),
            transient_ram_mb=round(peak_child_mb, 2),
            reclaimed=True,
        )


def _main() -> None:
    parser = argparse.ArgumentParser(description="N.A.D.I.A. transient OCR worker subprocess")
    parser.add_argument("image_path", type=Path)
    parser.add_argument("--engine", default="auto", choices=["auto", "winrt", "tesseract"])
    args = parser.parse_args()
    result = run_ocr_in_process(args.image_path, engine=args.engine)
    print(json.dumps(result))


if __name__ == "__main__":
    _main()
