"""Clause-scoped handling of spoken clinical self-corrections."""

import re
from typing import Any, Dict, List, TypedDict


_TRIGGER = re.compile(
    r"\b(?:"
    r"wait\s*,?\s*scratch\s+that|scratch\s+that|"
    r"wait\s*,?\s*make\s+that|make\s+that|"
    r"no\s*,?\s*actually|actually|i\s+mean|"
    r"correction|disregard\s+that|disregard"
    r")\b",
    re.IGNORECASE,
)
_BOUNDARY = re.compile(r"(?<!\.)\.(?!\.)|[!?;\n,]")
_CORRECTION_PREFIX = re.compile(
    r"^(?:(?:wait|no)\s*,?\s*)?(?:(?:make\s+that|correction|i\s+mean|actually)"
    r"\s*[,:\-]?\s*)+",
    re.IGNORECASE,
)
_MEASURE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:units?|mcg|micrograms?|mg|grams?|g|"
    r"ml|milliliters?|l|liters?|mmhg|bpm)\b",
    re.IGNORECASE,
)
_DISCARD_WORDS = re.compile(r"^(?:never\s*mind|nevermind|disregard|cancel)\b", re.I)


class VerbalRollbackState(TypedDict, total=False):
    raw_transcript: str
    cleaned_transcript: str
    rollback_triggered: bool
    discarded_segments: List[str]
    rollback_confidence: float


def _trim_clause(value: str) -> str:
    return value.strip(" \t\r\n,;:-")


def resolve_verbal_rollbacks(transcript: str) -> Dict[str, Any]:
    """Remove cancelled clauses while retaining unaffected earlier facts."""
    working = transcript.strip()
    discarded: List[str] = []
    confidence = 1.0
    triggered = False

    while True:
        match = _TRIGGER.search(working)
        if match is None:
            break
        triggered = True

        prefix = working[:match.start()]
        prefix_without_separator = prefix.rstrip(" \t\r\n,;:-")
        boundaries = list(_BOUNDARY.finditer(prefix_without_separator))
        clause_start = boundaries[-1].end() if boundaries else 0
        cancelled = _trim_clause(
            prefix_without_separator[clause_start:]
        ).rstrip(".!? ")
        retained = prefix[:clause_start].rstrip()
        if retained and prefix_without_separator[clause_start:clause_start + 1] in ".!?;\n":
            retained = retained.rstrip()

        remainder = working[match.end():].lstrip(" \t\r\n,;:-")
        correction_prefix = _CORRECTION_PREFIX.match(remainder)
        next_trigger = _TRIGGER.search(
            remainder,
            correction_prefix.end() if correction_prefix else 0,
        )
        sentence_end = re.search(r"[.!?;\n]", remainder)
        ends = [
            position
            for position in (
                next_trigger.start() if next_trigger else None,
                sentence_end.start() if sentence_end else None,
            )
            if position is not None
        ]
        replacement_end = min(ends) if ends else len(remainder)
        candidate = _trim_clause(remainder[:replacement_end])
        correction = _CORRECTION_PREFIX.sub("", candidate).strip()
        if _DISCARD_WORDS.match(correction):
            correction = ""

        if cancelled:
            discarded.append(cancelled)

        if correction:
            old_measure = _MEASURE.search(cancelled)
            new_measure = _MEASURE.match(correction)
            correction_is_measure_only = bool(
                new_measure and not correction[new_measure.end():].strip(" ,;:")
            )
            if old_measure and correction_is_measure_only:
                replacement = (
                    cancelled[:old_measure.start()]
                    + correction
                    + cancelled[old_measure.end():]
                )
            elif old_measure and new_measure:
                replacement = (
                    cancelled[:old_measure.start()]
                    + correction
                )
            else:
                replacement = correction
            working = " ".join(part for part in (retained, replacement) if part)
            if sentence_end and replacement_end == sentence_end.start():
                working += remainder[sentence_end.start()]
            working += remainder[
                replacement_end + (1 if sentence_end and replacement_end == sentence_end.start() else 0):
            ]
            confidence = min(confidence, 0.96)
        else:
            working = retained + remainder[replacement_end:]
            confidence = min(confidence, 0.65 if cancelled else 0.75)

        working = re.sub(r"\s+", " ", working).strip()
        if not re.search(r"\w", working):
            working = ""

    if triggered and not discarded:
        confidence = min(confidence, 0.65)

    return {
        "cleaned_transcript": working,
        "rollback_triggered": triggered,
        "discarded_segments": discarded,
        "rollback_confidence": confidence,
    }


def verbal_rollback_node(state: VerbalRollbackState) -> Dict[str, Any]:
    """LangGraph-compatible state node for verbal error rollback."""
    transcript = state.get("raw_transcript") or state.get("cleaned_transcript") or ""
    return resolve_verbal_rollbacks(transcript)


def build_verbal_rollback_graph() -> Any:
    """Build a standalone LangGraph containing the rollback node."""
    from langgraph.graph import END, StateGraph

    graph = StateGraph(VerbalRollbackState)
    graph.add_node("verbal_rollback", verbal_rollback_node)
    graph.set_entry_point("verbal_rollback")
    graph.add_edge("verbal_rollback", END)
    return graph.compile()


if __name__ == "__main__":
    import json

    from tier2_nlp.asr_engine import evaluate_wer
    from tier2_nlp.dart_pipeline import format_to_dart_schema
    from tier2_nlp.redaction_pipeline import run_redaction

    reference = (
        "Patient Jonathan Harker, MRN48291. At 1400 hours, the patient became "
        "acutely diaphoretic and tachypneic, complaining of severe retro-sternal "
        "chest pain radiating to the left jaw."
    )
    baseline = (
        "Patient Jonathan Harker, MRN48291. At 1400 hours, the patient became "
        "acutely diaphoretic and techipnic, complaining of severe retro-sternal "
        "chest pain radiating to theleft jaw."
    )
    print(
        "Baseline cardiac handoff WER:",
        json.dumps(evaluate_wer(reference, baseline), sort_keys=True),
    )

    cases = [
        (
            "BP is 140 over 90. Administer 10 units of insulin... "
            "wait, scratch that, make that 5 units.",
            ("10 units", "BP is 140 over 90.", "5 units"),
        ),
        (
            "Start 500 mL normal saline, correction, 250 mL bolus.",
            ("500 mL", None, "250 mL"),
        ),
        (
            "Patient denies chest pain, wait, scratch that, "
            "patient reports mild chest tightness.",
            ("denies chest pain", None, "reports mild chest tightness"),
        ),
    ]
    for transcript, (cancelled, preserved, replacement) in cases:
        resolved = resolve_verbal_rollbacks(transcript)
        assert cancelled not in resolved["cleaned_transcript"]
        if preserved:
            assert preserved in resolved["cleaned_transcript"]
        assert replacement in resolved["cleaned_transcript"]
        print("Rollback:", resolved)

    clinical_note = (
        "Patient Ava Example, MRN48291. BP is 140 over 90. "
        "Administer 10 units of insulin... wait, scratch that, make that 5 units."
    )
    rolled_back = resolve_verbal_rollbacks(clinical_note)
    redacted = run_redaction(rolled_back["cleaned_transcript"], redact_mrn=True)
    assert "<PERSON>" in redacted["scrubbed_text"]
    assert "<MEDICAL_RECORD_NUMBER>" in redacted["scrubbed_text"]
    assert "MRN48291" not in redacted["scrubbed_text"]
    assert "10 units" not in redacted["scrubbed_text"]
    dart_note = format_to_dart_schema(redacted["scrubbed_text"])
    assert dart_note["confidence_color"] == (
        "Green" if dart_note["confidence_score"] >= 0.85 else "Red"
    )
    print(
        "Tier 2 flow:",
        json.dumps(
            {
                "redacted_text": redacted["scrubbed_text"],
                "dart_note": dart_note,
                "discarded_segments": rolled_back["discarded_segments"],
            },
            indent=2,
        ),
    )
