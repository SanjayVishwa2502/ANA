"""Compatibility API backed by the local hybrid PII/PHI redaction engine."""

import re
from typing import Any, Dict, Mapping, Optional, Tuple, Union

from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine

from mrn_utils import extract_spoken_mrn
from tier1_handoff import Tier1Handoff, validate_tier1_handoff
from tier2_nlp.redaction_engine import (
    HybridPHIRedactor,
    get_default_redactor,
)


def get_redaction_engines() -> Tuple[AnalyzerEngine, AnonymizerEngine]:
    """Return the cached Presidio engines for existing callers."""
    redactor = get_default_redactor()
    return redactor.analyzer, redactor.anonymizer


def extract_redacted_phi(text: str) -> Dict[str, Any]:
    """Extract routing metadata before redaction; callers must keep it off note text."""
    patient_name_match = re.search(
        r"\bPatient\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})",
        text,
    )
    return {
        "extracted_mrn": extract_spoken_mrn(text) or "",
        "extracted_patient_name": (
            patient_name_match.group(1) if patient_name_match else ""
        ),
    }


def run_redaction(
    text: Union[str, Mapping[str, Any]],
    *,
    redact_mrn: bool = True,
) -> Dict[str, Any]:
    """Redact text while preserving the previous Tier 2 result keys.

    MRNs are always masked in the returned clinical text. The flag remains for
    caller compatibility; routing identifiers are preserved separately in
    ``patient_id``.
    """
    del redact_mrn
    tier1_handoff: Optional[Tier1Handoff] = None
    if isinstance(text, Mapping):
        tier1_handoff = validate_tier1_handoff(text)
        text = tier1_handoff["raw_clinical_text"]
    if not isinstance(text, str):
        raise TypeError("text must be a string or a Tier 1 handoff mapping")

    anchor_info = extract_redacted_phi(text)
    is_visual_chart = (
        tier1_handoff is not None
        and tier1_handoff["source_modality"] == "VISUAL_CHART"
    )
    excluded_tokens = (
        {"spo2", "hr", "bp", "rr", "iv"}
        if is_visual_chart
        else None
    )
    redaction = get_default_redactor().redact_text(
        text,
        excluded_tokens=excluded_tokens,
    )
    result = {
        "scrubbed_text": redaction["redacted_text"],
        "entities_detected": redaction["entities_masked"],
        "entities_masked": redaction["entities_masked"],
        "phi_detected_count": redaction["phi_detected_count"],
        "patient_id": (
            tier1_handoff["patient_id"]
            if tier1_handoff is not None
            else anchor_info["extracted_mrn"]
        ),
        "patient_name_pre_redact": (
            "" if is_visual_chart else anchor_info["extracted_patient_name"]
        ),
    }
    if tier1_handoff is not None:
        result["tier1_handoff"] = tier1_handoff
    return result


if __name__ == "__main__":
    sample = (
        "Patient Ava Example, MRN48291. Contact 555-0198 or ava@example.test. "
        "DOB: 01/02/1980. BP 120/80."
    )
    result = run_redaction(sample)
    print(result["scrubbed_text"])
