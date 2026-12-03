"""Compatibility async entry point for visual chart background jobs."""

from os import PathLike
from typing import Any, Callable, Dict, Optional, Sequence, Union

from tier1_perception.audio_pipeline import PatientContextAnchor
from tier1_perception.offline_edge_buffer import OfflineEdgeBuffer
from tier1_perception.tier1_ingestion import Tier1IngestionController

VisualInput = Union[str, bytes, PathLike[str]]


async def parse_visual_chart_async(
    image_batch: Union[VisualInput, Sequence[VisualInput]],
    *,
    anchor_session: Optional[PatientContextAnchor] = None,
    selected_patient_id: Optional[str] = None,
    edge_buffer: Optional[OfflineEdgeBuffer] = None,
    edge_pipeline_callback: Optional[Callable[[bytes, Dict[str, Any]], Any]] = None,
    is_online: Optional[bool] = None,
) -> Dict[str, Any]:
    """Capture a visual batch through the shared online/offline Tier 1 controller."""
    if not image_batch:
        raise ValueError("At least one chart image is required.")

    controller = Tier1IngestionController(
        anchor_session=anchor_session,
        edge_buffer=edge_buffer,
        edge_pipeline_callback=edge_pipeline_callback,
    )
    return controller.submit_visual_chart_async(
        image_batch,
        selected_patient_id=selected_patient_id,
        is_online=is_online,
    )
