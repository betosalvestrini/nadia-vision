"""Dynamic Optical Context Recall (zero-residency OCR skill index & Gate 5)."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "and", "or", "but", "if", "then", "so", "as", "at", "by", "in", "on",
        "of", "to", "for", "from", "with", "about", "into", "over", "after", "before", "we",
        "you", "i", "me", "my", "our", "your", "us", "it", "its", "this", "that", "these",
        "those", "is", "are", "was", "were", "be", "been", "being", "do", "does", "did", "have",
        "has", "had", "can", "could", "would", "should", "will", "shall", "may", "might", "what",
        "when", "where", "which", "who", "how", "why", "last", "previous", "earlier", "recall",
        "remember", "conversation", "conversations", "chat", "chats", "talked", "discussed",
        "said", "told", "asked", "please", "tell",
    }
)

OPTICAL_RECALL_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "recall_archived_context",
        "description": (
            "Search image-archived past conversation pages and invoke a transient on-disk "
            "OCR worker (Indra/Myna/franken_ocr) to extract relevant snippets into context."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keywords or topic to locate in archived context pages.",
                },
                "session_id": {
                    "type": "string",
                    "description": "Optional session identifier to narrow recall scope.",
                },
                "limit": {
                    "type": "integer",
                    "default": 3,
                    "description": "Maximum number of archived pages to inspect.",
                },
            },
            "required": ["query"],
        },
    },
}


class OpticalRecallConfig(BaseModel):
    engine_id: str = "indra-ocr"
    max_transient_ram_mb: float = 200.0
    reclaim_on_exit: bool = True
    archive_dir: Path = Field(
        default_factory=lambda: (
            Path(os.environ.get("NADIA_HOME", Path.home() / ".nadia")) / "optical_archive"
        )
    )


class ArchivedContextPage(BaseModel):
    """Archived conversation/document page with provenance metadata."""

    page_id: str
    session_id: str
    turn_range: str
    image_path: str
    source_id: str | None = None
    content_hash: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    tags: list[str] = Field(default_factory=list)
    summary: str = ""
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class RecallResult(BaseModel):
    page_id: str
    extracted_text: str
    transient_ram_mb: float = Field(ge=0)
    reclaimed: bool = True


class OpticalRecallGateResult(BaseModel):
    engine_id: str
    transient_ram_mb: float
    leaked_ram_mb: float
    max_transient_mb: float = 200.0
    max_leak_mb: float = 5.0
    passed_transient_cap: bool
    passed_reclamation: bool
    overall_pass: bool
    notes: list[str] = Field(default_factory=list)


def evaluate_optical_recall_gate(
    engine_id: str,
    transient_ram_mb: float,
    leaked_ram_mb: float,
    max_transient_mb: float = 200.0,
    max_leak_mb: float = 5.0,
) -> OpticalRecallGateResult:
    passed_cap = transient_ram_mb <= max_transient_mb
    passed_reclaim = leaked_ram_mb <= max_leak_mb
    notes: list[str] = []
    if not passed_cap:
        notes.append(
            f"Transient OCR RAM ({transient_ram_mb:.1f} MB) exceeded {max_transient_mb:.1f} MB."
        )
    if not passed_reclaim:
        notes.append(
            f"OCR worker retained {leaked_ram_mb:.1f} MB after exit "
            f"(threshold <= {max_leak_mb:.1f} MB)."
        )
    return OpticalRecallGateResult(
        engine_id=engine_id,
        transient_ram_mb=round(transient_ram_mb, 2),
        leaked_ram_mb=round(leaked_ram_mb, 2),
        max_transient_mb=max_transient_mb,
        max_leak_mb=max_leak_mb,
        passed_transient_cap=passed_cap,
        passed_reclamation=passed_reclaim,
        overall_pass=passed_cap and passed_reclaim,
        notes=notes,
    )


class OcrSkillWorker(Protocol):
    def extract_text(self, image_path: Path, page_id: str) -> RecallResult: ...


class OpticalMemoryIndex:
    """Zero-RAM-residency JSON disk index for image-archived conversation pages."""

    def __init__(self, archive_dir: Path | None = None) -> None:
        base = archive_dir or (
            Path(os.environ.get("NADIA_HOME", Path.home() / ".nadia")) / "optical_archive"
        )
        self.archive_dir = Path(base)
        self.index_path = self.archive_dir / "index.json"
        self._cache_mtime_ns: int | None = None
        self._cache_pages: list[ArchivedContextPage] | None = None

    def _load(self) -> list[ArchivedContextPage]:
        if not self.index_path.exists():
            self._cache_mtime_ns = None
            self._cache_pages = []
            return []
        try:
            mtime_ns = self.index_path.stat().st_mtime_ns
        except OSError:
            return []
        if self._cache_pages is not None and self._cache_mtime_ns == mtime_ns:
            return list(self._cache_pages)
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        pages = [ArchivedContextPage.model_validate(item) for item in raw]
        self._cache_mtime_ns = mtime_ns
        self._cache_pages = pages
        return list(pages)

    def _save(self, pages: list[ArchivedContextPage]) -> None:
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        payload = [p.model_dump(mode="json") for p in pages]
        tmp = self.index_path.with_name(f".{self.index_path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.index_path)
        try:
            self._cache_mtime_ns = self.index_path.stat().st_mtime_ns
        except OSError:
            self._cache_mtime_ns = None
        self._cache_pages = list(pages)

    def archive_page(
        self,
        page_id: str,
        session_id: str,
        turn_range: str,
        image_path: str | Path,
        tags: list[str] | None = None,
        summary: str = "",
        source_id: str | None = None,
        content_hash: str | None = None,
        confidence: float | None = None,
    ) -> ArchivedContextPage:
        pages = [p for p in self._load() if p.page_id != page_id]
        entry = ArchivedContextPage(
            page_id=page_id,
            session_id=session_id,
            turn_range=turn_range,
            image_path=str(image_path),
            source_id=source_id,
            content_hash=content_hash,
            confidence=confidence,
            tags=list(tags or []),
            summary=summary,
        )
        pages.append(entry)
        self._save(pages)
        return entry

    def list_pages(self, session_id: str | None = None) -> list[ArchivedContextPage]:
        pages = self._load()
        if session_id:
            return [p for p in pages if p.session_id == session_id]
        return pages

    def recent(
        self,
        session_id: str | None = None,
        limit: int = 3,
    ) -> list[ArchivedContextPage]:
        """Return the most recently archived pages (newest first)."""
        candidates = self.list_pages(session_id=session_id)
        candidates.sort(key=lambda p: p.created_at, reverse=True)
        return candidates[:limit]

    def search(
        self,
        query: str,
        session_id: str | None = None,
        limit: int = 5,
    ) -> list[ArchivedContextPage]:
        raw_tokens = re.findall(r"[a-z0-9_\-]+", query.lower())
        tokens = [t for t in raw_tokens if len(t) > 1 and t not in _STOP_WORDS]
        if not tokens:
            # Generic recency query (e.g., "recall the last conversation we had") -> newest pages.
            return self.recent(session_id=session_id, limit=limit)

        candidates = self.list_pages(session_id=session_id)
        scored: list[tuple[int, int, str, ArchivedContextPage]] = []
        for page in candidates:
            haystack = " ".join([page.page_id, page.summary, *page.tags]).lower()
            hay_tokens = set(re.findall(r"[a-z0-9]+", haystack.replace("_", " ")))
            exact_hits = sum(2 for tok in tokens if tok in hay_tokens)
            sub_hits = sum(1 for tok in tokens if tok in haystack and tok not in hay_tokens)
            score = exact_hits + sub_hits
            if score > 0:
                scored.append((exact_hits, score, page.created_at, page))

        scored.sort(key=lambda pair: (pair[0], pair[1], pair[2]), reverse=True)
        return [page for _, _, _, page in scored[:limit]]

    def recall_with_ocr(
        self,
        query: str,
        worker: OcrSkillWorker | None = None,
        session_id: str | None = None,
        limit: int = 3,
    ) -> list[tuple[ArchivedContextPage, RecallResult | None]]:
        """Search archived pages and optionally run transient OCR on matched PNG files."""
        matches = self.search(query, session_id=session_id, limit=limit)
        if not matches and worker is not None:
            # When index summaries are intentionally blank (pure optical recall), inspect latest.
            matches = self.recent(session_id=session_id, limit=limit)

        results: list[tuple[ArchivedContextPage, RecallResult | None]] = []
        for page in matches:
            img_path = Path(page.image_path)
            if worker is not None and img_path.is_file():
                rec = worker.extract_text(img_path, page.page_id)
                results.append((page, rec))
            else:
                results.append((page, None))
        return results
