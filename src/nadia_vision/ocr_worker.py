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
import urllib.request
from pathlib import Path
from typing import Any

from nadia_vision.optical_recall import RecallResult

_PPOCR_REC_URL = "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/rec.onnx"
_PPOCR_DICT_URL = "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/dict.txt"


def default_ppocr_dir() -> Path:
    """Return the default cache directory for the cross-platform PP-OCR ONNX model."""
    override = os.environ.get("NADIA_OCR_MODEL_DIR")
    if override:
        return Path(override)
    nadia_home = Path(os.environ.get("NADIA_HOME", Path.home() / ".nadia"))
    return nadia_home / "sidecars" / "ppocr-en-v5"


def _download_atomic(url: str, dest: Path, timeout_s: float = 60.0) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:  # noqa: S310
        tmp.write_bytes(resp.read())
    os.replace(tmp, dest)


def ensure_ppocr_onnx_model(model_dir: Path | None = None) -> tuple[Path, Path]:
    """Ensure English PP-OCRv5 mobile ONNX recognition model + dict exist on disk."""
    target_dir = Path(model_dir) if model_dir is not None else default_ppocr_dir()
    rec_path = target_dir / "rec.onnx"
    dict_path = target_dir / "dict.txt"
    if not rec_path.is_file():
        _download_atomic(_PPOCR_REC_URL, rec_path)
    if not dict_path.is_file():
        _download_atomic(_PPOCR_DICT_URL, dict_path)
    return rec_path, dict_path


def _is_ppocr_available() -> bool:
    try:
        import numpy  # noqa: F401
        import onnxruntime  # noqa: F401
        from PIL import Image  # noqa: F401

        return True
    except ImportError:
        return False


def _segment_text_lines(gray: Any) -> list[Any]:
    """Segment a grayscale rendered page into cropped single-line arrays (pure numpy)."""
    import numpy as np

    arr = np.asarray(gray)
    if arr.ndim != 2 or arr.size == 0:
        return []
    h, w = arr.shape
    ink = arr < 210
    row_counts = ink.sum(axis=1)
    row_active = row_counts >= 2

    # Group contiguous active row spans.
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for y in range(h):
        if row_active[y]:
            if start is None:
                start = y
        elif start is not None:
            spans.append((start, y))
            start = None
    if start is not None:
        spans.append((start, h))

    # Merge tiny vertical gaps (<= 3 px) belonging to the same line (e.g., diacritics/i-dots).
    merged: list[tuple[int, int]] = []
    for y0, y1 in spans:
        if merged and (y0 - merged[-1][1]) <= 3:
            merged[-1] = (merged[-1][0], y1)
        else:
            merged.append((y0, y1))

    lines: list[Any] = []
    for y0, y1 in merged:
        band_h = y1 - y0
        # Filter out full-width horizontal divider rules (e.g., header underline).
        if band_h <= 4 and float(np.median(row_counts[y0:y1])) / max(w, 1) >= 0.55:
            continue
        if band_h < 8:
            continue
        pad_y0 = max(0, y0 - 6)
        pad_y1 = min(h, y1 + 6)
        band = arr[pad_y0:pad_y1, :]
        col_active = (arr[y0:y1, :] < 210).sum(axis=0) >= 1
        xs = np.flatnonzero(col_active)
        if xs.size == 0:
            continue
        pad_x0 = max(0, int(xs[0]) - 8)
        pad_x1 = min(w, int(xs[-1]) + 9)
        crop = band[:, pad_x0:pad_x1]
        if crop.size > 0:
            lines.append(crop)
    return lines


def _ctc_decode(logits: Any, dict_lines: list[str]) -> str:
    """Greedy CTC decoder for PaddleOCR recognition logits (blank=0, trailing=space)."""
    import numpy as np

    arr = np.asarray(logits)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] == 0:
        return ""
    num_classes = arr.shape[1]
    charset = [""] + list(dict_lines)
    if " " not in dict_lines and num_classes > len(charset):
        charset.append(" ")
    indices = np.argmax(arr, axis=-1)
    chars: list[str] = []
    prev = -1
    for raw_idx in indices:
        idx = int(raw_idx)
        if idx != 0 and idx != prev and idx < len(charset):
            chars.append(charset[idx])
        prev = idx
    return "".join(chars).strip()


def _onnx_ppocr_ocr(image_path: Path, model_dir: Path | None = None) -> str:
    """Run pure ONNX Runtime + Pillow + NumPy PP-OCR recognition on a local PNG/JPEG."""
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    rec_path, dict_path = ensure_ppocr_onnx_model(model_dir)
    dict_lines = dict_path.read_text(encoding="utf-8").splitlines()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.log_severity_level = 3
    sess = ort.InferenceSession(
        str(rec_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    inp = sess.get_inputs()[0]
    shape_h = inp.shape[2] if len(inp.shape) >= 3 else None
    target_h = int(shape_h) if isinstance(shape_h, int) and shape_h > 0 else 48

    gray = np.asarray(Image.open(image_path).convert("L"))
    line_crops = _segment_text_lines(gray)
    if not line_crops:
        line_crops = [gray]

    decoded_lines: list[str] = []
    for line in line_crops:
        lh, lw = line.shape
        target_w = max(32, int(round(lw * (target_h / max(lh, 1)))))
        resized = Image.fromarray(line).convert("RGB").resize(
            (target_w, target_h), Image.Resampling.BILINEAR
        )
        tensor = (np.asarray(resized, dtype=np.float32) / 255.0 - 0.5) / 0.5
        tensor = np.transpose(tensor, (2, 0, 1))[np.newaxis, ...]
        logits = sess.run(None, {inp.name: tensor})[0]
        text = _ctc_decode(logits, dict_lines)
        if text:
            decoded_lines.append(text)
    return "\n".join(decoded_lines)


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
                chosen = "onnx-ppocr" if _is_ppocr_available() else "tesseract"
        else:
            cached = (default_ppocr_dir() / "rec.onnx").is_file()
            if _is_ppocr_available() and (cached or not shutil.which("tesseract")):
                chosen = "onnx-ppocr"
            else:
                chosen = "tesseract"

    if chosen == "winrt":
        text = _winrt_ocr_sync(image_path)
    elif chosen == "onnx-ppocr":
        text = _onnx_ppocr_ocr(image_path)
    elif chosen == "tesseract":
        text = _tesseract_ocr(image_path)
    elif chosen == "apple_vision":
        if sys.platform != "darwin":
            raise RuntimeError("apple_vision OCR is only available on macOS.")
        raise RuntimeError(
            "apple_vision OCR requires optional PyObjC Vision bindings; "
            "use 'onnx-ppocr' or 'tesseract' as cross-platform fallback."
        )
    else:
        raise ValueError(
            f"Unsupported OCR engine '{engine}'. "
            "Use 'auto', 'winrt', 'onnx-ppocr', 'tesseract', or 'apple_vision'."
        )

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
    parser.add_argument(
        "--engine",
        default="auto",
        choices=["auto", "winrt", "onnx-ppocr", "tesseract", "apple_vision"],
    )
    args = parser.parse_args()
    result = run_ocr_in_process(args.image_path, engine=args.engine)
    print(json.dumps(result))


if __name__ == "__main__":
    _main()
