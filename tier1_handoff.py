"""Shared Tier 1 to Tier 2 payload contract."""

from typing import Any, Literal, Mapping, Optional, TypedDict


class Tier1Handoff(TypedDict):
    patient_id: Optional[str]
    source_modality: Literal["AUDIO", "TEXT", "VISUAL_CHART"]
    anchor_method: Optional[str]
    raw_clinical_text: str
    timestamp: str
    offline_queued: bool


TIER1_HANDOFF_FIELDS = frozenset(
    {
        "patient_id",
        "source_modality",
        "anchor_method",
        "raw_clinical_text",
        "timestamp",
        "offline_queued",
    }
)


def validate_tier1_handoff(value: Mapping[str, Any]) -> Tier1Handoff:
    """Validate and copy the exact shared handoff shape."""
    if set(value) != TIER1_HANDOFF_FIELDS:
        raise ValueError("Tier 1 handoff must contain exactly the six contract fields.")
    if not isinstance(value["source_modality"], str) or value["source_modality"] not in {
        "AUDIO",
        "TEXT",
        "VISUAL_CHART",
    }:
        raise ValueError("Tier 1 source_modality must be AUDIO, TEXT, or VISUAL_CHART.")
    if value["patient_id"] is not None and not isinstance(value["patient_id"], str):
        raise ValueError("Tier 1 patient_id must be text or None.")
    if value["anchor_method"] is not None and not isinstance(value["anchor_method"], str):
        raise ValueError("Tier 1 anchor_method must be text or None.")
    if not isinstance(value["raw_clinical_text"], str):
        raise ValueError("Tier 1 raw_clinical_text must be text.")
    if not isinstance(value["timestamp"], str):
        raise ValueError("Tier 1 timestamp must be text.")
    if not isinstance(value["offline_queued"], bool):
        raise ValueError("Tier 1 offline_queued must be boolean.")
    return {
        "patient_id": value["patient_id"],
        "source_modality": value["source_modality"],
        "anchor_method": value["anchor_method"],
        "raw_clinical_text": value["raw_clinical_text"],
        "timestamp": value["timestamp"],
        "offline_queued": value["offline_queued"],
    }
