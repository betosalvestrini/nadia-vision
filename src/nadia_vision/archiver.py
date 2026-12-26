"""Render overflowed conversation turns into compact grayscale PNG pages for OCR recall."""

from __future__ import annotations

import hashlib
import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from nadia_vision.optical_recall import ArchivedContextPage, OpticalMemoryIndex


def _load_font(font_size: int) -> Any:
    from PIL import ImageFont

    candidates = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/consola.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, font_size)
            except OSError:
                continue
    return ImageFont.load_default()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ConversationPageRenderer:
    """Renders text/turns into high-contrast, OCR-friendly grayscale PNG pages."""

    def __init__(
        self,
        width: int = 1200,
        margin: int = 48,
        font_size: int = 24,
        line_spacing: int = 10,
        max_lines_per_page: int = 38,
        wrap_chars: int = 86,
    ) -> None:
        self.width = width
        self.margin = margin
        self.font_size = font_size
        self.line_spacing = line_spacing
        self.max_lines_per_page = max_lines_per_page
        self.wrap_chars = wrap_chars

    def _wrap_text(self, text: str) -> list[str]:
        wrapped: list[str] = []
        for raw_line in text.splitlines() or [""]:
            if not raw_line.strip():
                wrapped.append("")
                continue
            wrapped.extend(
                textwrap.wrap(
                    raw_line,
                    width=self.wrap_chars,
                    break_long_words=True,
                    break_on_hyphens=False,
                )
            )
        return wrapped

    def render_pages(
        self,
        text: str,
        output_dir: Path,
        page_prefix: str = "page",
        header: str | None = None,
    ) -> list[tuple[Path, str]]:
        """Render text into 1+ compact PNG pages. Returns list of (png_path, sha256)."""
        from PIL import Image, ImageDraw

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        font = _load_font(self.font_size)
        header_font = _load_font(max(self.font_size - 4, 14))

        lines = self._wrap_text(text)
        chunks = [
            lines[i : i + self.max_lines_per_page]
            for i in range(0, max(len(lines), 1), self.max_lines_per_page)
        ]

        results: list[tuple[Path, str]] = []
        line_h = self.font_size + self.line_spacing
        header_h = 44 if header else 0

        for idx, chunk in enumerate(chunks, start=1):
            height = max(240, self.margin * 2 + header_h + line_h * max(len(chunk), 1))
            img = Image.new("L", (self.width, height), color=255)
            draw = ImageDraw.Draw(img)

            y = self.margin
            if header:
                label = f"{header} (p.{idx}/{len(chunks)})" if len(chunks) > 1 else header
                draw.text((self.margin, y), label, fill=40, font=header_font)
                y += self.font_size + 6
                draw.line([(self.margin, y), (self.width - self.margin, y)], fill=160, width=2)
                y += 14

            for ln in chunk:
                if ln:
                    draw.text((self.margin, y), ln, fill=0, font=font)
                y += line_h

            png_path = out_dir / (
                f"{page_prefix}.png" if len(chunks) == 1 else f"{page_prefix}_{idx:02d}.png"
            )
            img.save(png_path, format="PNG", optimize=True)
            results.append((png_path, _sha256_file(png_path)))
        return results


def archive_conversation_turns(
    index: OpticalMemoryIndex,
    session_id: str,
    turns: str | Sequence[dict[str, Any]],
    turn_range: str = "0-0",
    page_id_prefix: str | None = None,
    tags: list[str] | None = None,
    summary: str = "",
    renderer: ConversationPageRenderer | None = None,
) -> list[ArchivedContextPage]:
    """Render conversation turns to disk PNG(s) and register them in OpticalMemoryIndex."""
    if isinstance(turns, str):
        body = turns
    else:
        body_lines: list[str] = []
        for t in turns:
            role = str(t.get("role", "user")).upper()
            content = str(t.get("content", "")).strip()
            body_lines.append(f"{role}: {content}")
        body = "\n".join(body_lines)

    if page_id_prefix is not None:
        prefix = page_id_prefix
    else:
        body_digest = hashlib.sha256(body.encode("utf-8")).hexdigest()[:8]
        prefix = f"{session_id}_{turn_range.replace('-', '_')}_{body_digest}"
    pages_dir = index.archive_dir / "pages"
    r = renderer if renderer is not None else ConversationPageRenderer()
    rendered = r.render_pages(
        text=body,
        output_dir=pages_dir,
        page_prefix=prefix,
        header=f"Session {session_id} | Turns {turn_range}",
    )

    entries: list[ArchivedContextPage] = []
    for idx, (png_path, sha) in enumerate(rendered, start=1):
        pid = prefix if len(rendered) == 1 else f"{prefix}_p{idx:02d}"
        entry = index.archive_page(
            page_id=pid,
            session_id=session_id,
            turn_range=turn_range,
            image_path=png_path,
            tags=tags,
            summary=summary,
            content_hash=sha,
        )
        entries.append(entry)
    return entries
