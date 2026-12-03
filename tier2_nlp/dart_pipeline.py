"""Backward-compatible DART API backed by the local Ollama/rule engine."""

import json
from numbers import Real
from typing import Any, Dict, Literal, Mapping, Optional

from pydantic import ConfigDict, Field

from tier1_handoff import validate_tier1_handoff
from tier2_nlp.dart_flowsheet_engine import (
    DARTFlowsheetEngine,
    DARTFlowsheetPayload,
    get_default_dart_flowsheet_engine,
)


class DARTNote(DARTFlowsheetPayload):
    """Compatibility schema retaining the previous title-case color field."""

    model_config = ConfigDict(extra="allow")

    confidence_color: Literal["Green", "Red"] = Field(
        description="Legacy confidence color; use confidence_badge for new code."
    )


class _ScoredTextList(list):
    def __init__(self, values, owner, category):
        super().__init__(values)
        self.owner = owner
        self.category = category

    def __contains__(self, value):
        if isinstance(value, str):
            return any(
                isinstance(item, Mapping) and item.get("text") == value
                for item in self
            )
        return super().__contains__(value)

    def append(self, value):
        if isinstance(value, str):
            value = {"text": value, "confidence": 0.82, "status": "RED"}
            uncertain_fields = list(self.owner.get("uncertain_fields", []))
            field_name = f"{self.category}[{len(self)}]"
            if field_name not in uncertain_fields:
                uncertain_fields.append(field_name)
            self.owner["uncertain_fields"] = uncertain_fields
            self.owner["requires_manual_flag"] = True
        super().append(value)


class _ScoredVitalValue(dict):
    def __eq__(self, other):
        if isinstance(other, Real):
            return self.get("value") == other
        return super().__eq__(other)


class _ScoredVitalsDict(dict):
    def __init__(self, values, owner):
        super().__init__()
        self.owner = owner
        for field, value in values.items():
            self[field] = value

    def __setitem__(self, field, value):
        if isinstance(value, Real) and not isinstance(value, bool):
            value = _ScoredVitalValue(
                value=value,
                confidence=0.82,
                status="RED",
            )
            uncertain_fields = list(self.owner.get("uncertain_fields", []))
            if field not in uncertain_fields:
                uncertain_fields.append(field)
            self.owner["uncertain_fields"] = uncertain_fields
            self.owner["requires_manual_flag"] = True
        elif isinstance(value, Mapping) and "value" in value:
            value = _ScoredVitalValue(value)
        super().__setitem__(field, value)


class _LegacyPayloadDict(dict):
    def __init__(self, values):
        super().__init__()
        for key, value in values.items():
            self[key] = value

    def __setitem__(self, key, value):
        if key in {"data", "action", "response", "teaching"}:
            value = _ScoredTextList(value, self, key)
        elif key == "flowsheet_vitals":
            value = _ScoredVitalsDict(value, self)
        super().__setitem__(key, value)
        if key == "confidence_score":
            super().__setitem__("overall_confidence", value)
        elif key == "confidence_badge":
            super().__setitem__("overall_badge", value)


def _legacy_payload(payload: DARTFlowsheetPayload) -> Dict[str, Any]:
    result = _LegacyPayloadDict(payload.model_dump())
    result["confidence_score"] = payload.overall_confidence
    result["confidence_badge"] = payload.overall_badge
    result["confidence_color"] = (
        "Green" if payload.overall_badge == "GREEN" else "Red"
    )
    return result


def extract_dart_rule_based(redacted_text: str) -> Dict[str, Any]:
    """Compatibility entry point for the content-derived local parser."""
    payload = DARTFlowsheetEngine(use_ollama=False).generate(redacted_text)
    return _legacy_payload(payload)


def format_to_dart_schema(
    redacted_text: str,
    force_low_confidence: bool = False,
    *,
    tier1_handoff: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate a validated DART and flowsheet payload using local inference only."""
    if tier1_handoff is not None:
        validate_tier1_handoff(tier1_handoff)
    payload = get_default_dart_flowsheet_engine().generate(
        redacted_text,
        force_low_confidence=force_low_confidence,
    )
    return _legacy_payload(payload)


if __name__ == "__main__":
    sample = (
        "Patient <PERSON>, <MEDICAL_RECORD_NUMBER>. At 1400 hours the patient "
        "reported severe retro-sternal chest pain radiating to the left jaw. "
        "Vitals: HR 112 bpm, BP 165/95, SpO2 89%, RR 24. Administered "
        "0.4 mg nitroglycerin. Patient reported pain improved."
    )
    result = format_to_dart_schema(sample)
    print(json.dumps(result, indent=2))
