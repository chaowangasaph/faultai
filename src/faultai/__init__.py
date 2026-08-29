"""FaultAI — YOLO vision detection + RAG retrieval + LLM diagnosis.

Import submodules directly to keep heavy dependencies (torch, streamlit, ...)
out of the import path:

    from faultai.detector import YOLODetector
    from faultai.llm import OllamaLLM
    from faultai.utils import draw_bbox
"""

__version__ = "0.1.0"
