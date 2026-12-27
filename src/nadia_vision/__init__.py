"""N.A.D.I.A. Layer 5 (Service 5): Knowledge & Dynamic Optical Context Recall."""

from nadia_vision.archiver import ConversationPageRenderer, archive_conversation_turns
from nadia_vision.ocr_worker import (
    SubprocessOcrWorker,
    ensure_ppocr_onnx_model,
    run_ocr_in_process,
)
from nadia_vision.optical_recall import (
    OPTICAL_RECALL_TOOL_SCHEMA,
    ArchivedContextPage,
    OcrSkillWorker,
    OpticalMemoryIndex,
    OpticalRecallConfig,
    OpticalRecallGateResult,
    RecallResult,
    evaluate_optical_recall_gate,
)

__version__ = "0.4.0"

__all__ = [
    "OPTICAL_RECALL_TOOL_SCHEMA",
    "ArchivedContextPage",
    "ConversationPageRenderer",
    "OcrSkillWorker",
    "OpticalMemoryIndex",
    "OpticalRecallConfig",
    "OpticalRecallGateResult",
    "RecallResult",
    "SubprocessOcrWorker",
    "archive_conversation_turns",
    "ensure_ppocr_onnx_model",
    "evaluate_optical_recall_gate",
    "run_ocr_in_process",
]
