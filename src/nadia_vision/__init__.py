"""N.A.D.I.A. Layer 5 (Service 5): Knowledge & Dynamic Optical Context Recall."""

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

__version__ = "0.1.0"

__all__ = [
    "OPTICAL_RECALL_TOOL_SCHEMA",
    "ArchivedContextPage",
    "OcrSkillWorker",
    "OpticalMemoryIndex",
    "OpticalRecallConfig",
    "OpticalRecallGateResult",
    "RecallResult",
    "evaluate_optical_recall_gate",
]
