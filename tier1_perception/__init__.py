"""
Tier 1: Multimodal Perception & Acoustic Ingestion Layer
Includes Silero-VAD speech segmentation, Whisper ASR, verbal error recovery,
and asynchronous visual flowsheet parsing.
"""

from .audio_pipeline import (
    run_vad,
    transcribe_audio,
    verbal_error_recovery,
    run_perception_pipeline,
)
from .vlm_batch_parser import parse_visual_chart_async
from .tier1_ingestion import (
    Tier1IngestionController,
    ingest_visual_chart_stub,
    load_audio_resilient,
)
from .offline_edge_buffer import OfflineEdgeBuffer, get_default_offline_edge_buffer
from .visual_chart_pipeline import (
    VisualChartPipeline,
    extract_chart_with_qwen_vl,
    get_visual_chart_job,
    preprocess_visual_input,
    resume_pending_visual_job,
    submit_visual_chart_async,
)

__all__ = [
    "run_vad",
    "transcribe_audio",
    "verbal_error_recovery",
    "run_perception_pipeline",
    "parse_visual_chart_async",
    "Tier1IngestionController",
    "ingest_visual_chart_stub",
    "load_audio_resilient",
    "OfflineEdgeBuffer",
    "get_default_offline_edge_buffer",
    "VisualChartPipeline",
    "extract_chart_with_qwen_vl",
    "get_visual_chart_job",
    "preprocess_visual_input",
    "resume_pending_visual_job",
    "submit_visual_chart_async",
]
