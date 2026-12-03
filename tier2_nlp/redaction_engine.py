"""Local hybrid PII/PHI detection, masking, and planted-entity recall metrics."""

import importlib.util
import logging
import re
from functools import lru_cache
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig


logger = logging.getLogger(__name__)

_REDACTIONS = {
    "PERSON": "<PERSON>",
    "MEDICAL_RECORD_NUMBER": "<MEDICAL_RECORD_NUMBER>",
    "PHONE_NUMBER": "<PHONE_NUMBER>",
    "EMAIL_ADDRESS": "<EMAIL_ADDRESS>",
    "DATE_TIME": "<DATE_TIME>",
}
_RECOGNIZER_PATTERNS = {
    "PERSON": [
        (
            "patient_name",
            r"(?i)(?<=Patient\s)[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\b",
            0.92,
        ),
    ],
    "MEDICAL_RECORD_NUMBER": [
        (
            "mrn_prefix",
            r"(?i)\bMRN\s*[-:#]?\s*\d{4,}\b",
            0.99,
        ),
        ("mrn_compact", r"(?i)\bMRN\d{4,}\b", 0.99),
    ],
    "PHONE_NUMBER": [
        (
            "phone_international_or_domestic",
            r"(?<!\d)(?:\+?91[\s().-]?\d{5}[\s.-]?\d{5}|"
            r"\+?1[\s().-]?\d{3}[\s().-]?\d{3}[\s.-]?\d{4}|"
            r"\d{3}[\s.-]?\d{3}[\s.-]?\d{4})(?!\d)",
            0.92,
        ),
        ("phone_local_hyphenated", r"(?<!\d)\d{3}[- ]\d{4}(?!\d)", 0.90),
    ],
    "EMAIL_ADDRESS": [
        (
            "email_address",
            r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
            0.99,
        ),
    ],
    "DATE_TIME": [
        (
            "numeric_date",
            r"\b(?:0?[1-9]|1[0-2])[-/](?:0?[1-9]|[12]\d|3[01])[-/](?:19|20)?\d{2}\b",
            0.90,
        ),
        ("iso_date", r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b", 0.90),
        (
            "written_date",
            r"(?i)\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|"
            r"May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|"
            r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}\b",
            0.90,
        ),
    ],
}
_ENTITY_ALIASES = {
    "PERSON": "PERSON",
    "NAME": "PERSON",
    "MRN": "MEDICAL_RECORD_NUMBER",
    "MEDICAL_RECORD_NUMBER": "MEDICAL_RECORD_NUMBER",
    "PHONE": "PHONE_NUMBER",
    "PHONE_NUMBER": "PHONE_NUMBER",
    "EMAIL": "EMAIL_ADDRESS",
    "EMAIL_ADDRESS": "EMAIL_ADDRESS",
    "DATE": "DATE_TIME",
    "DOB": "DATE_TIME",
    "DATE_TIME": "DATE_TIME",
}
_CLINICAL_VITAL_PATTERNS = (
    re.compile(
        r"\b(?:BP|blood pressure)\s*(?:is|was|[:=])?\s*"
        r"\d{2,3}\s*(?:/|over)\s*\d{2,3}\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:heart\s*rate|HR|pulse|SpO2|O2\s*(?:sat(?:uration)?)?|"
        r"oxygen\s+saturation|respiratory\s+rate|RR|temperature|temp)"
        r"\s*(?:is|was|[:=])?\s*\d{1,3}(?:\.\d+)?\s*(?:bpm|%|°?\s*[CF])?\b",
        re.IGNORECASE,
    ),
)


def _create_analyzer() -> AnalyzerEngine:
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    last_error: Optional[Exception] = None
    available_models = [
        model_name
        for model_name in ("en_core_web_lg", "en_core_web_sm")
        if importlib.util.find_spec(model_name) is not None
    ]
    for model_name in available_models:
        try:
            provider = NlpEngineProvider(
                nlp_configuration={
                    "nlp_engine_name": "spacy",
                    "models": [{"lang_code": "en", "model_name": model_name}],
                }
            )
            analyzer = AnalyzerEngine(
                nlp_engine=provider.create_engine(),
                supported_languages=["en"],
            )
            logger.info("Presidio initialized with spaCy model %s", model_name)
            return analyzer
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            last_error = error
            logger.warning(
                "Could not initialize spaCy model %s (%s)",
                model_name,
                type(error).__name__,
            )

    if last_error is not None:
        raise RuntimeError(
            "Could not initialize en_core_web_lg or en_core_web_sm for PHI redaction."
        ) from last_error
    raise RuntimeError(
        "Install en_core_web_lg or en_core_web_sm before running PHI redaction."
    )


class HybridPHIRedactor:
    """Presidio + spaCy NER and custom PHI recognizers for local text redaction."""

    def __init__(
        self,
        analyzer: Optional[AnalyzerEngine] = None,
        anonymizer: Optional[AnonymizerEngine] = None,
    ) -> None:
        self.analyzer = analyzer if analyzer is not None else _create_analyzer()
        self.anonymizer = anonymizer if anonymizer is not None else AnonymizerEngine()
        self._register_custom_recognizers()

    def _register_custom_recognizers(self) -> None:
        registered = {
            recognizer.name
            for recognizer in self.analyzer.registry.recognizers
        }
        for entity_type, definitions in _RECOGNIZER_PATTERNS.items():
            recognizer_name = f"ANA_{entity_type}_Recognizer"
            if recognizer_name in registered:
                continue
            patterns = [
                Pattern(name=name, regex=regex, score=score)
                for name, regex, score in definitions
            ]
            self.analyzer.registry.add_recognizer(
                PatternRecognizer(
                    supported_entity=entity_type,
                    name=recognizer_name,
                    patterns=patterns,
                    supported_language="en",
                )
            )
            registered.add(recognizer_name)

    @staticmethod
    def _select_non_overlapping(results: Sequence[Any]) -> List[Any]:
        ranked = sorted(
            results,
            key=lambda item: (
                item.start,
                -item.score,
                -(item.end - item.start),
            ),
        )
        selected: List[Any] = []
        for result in ranked:
            if any(
                result.start < accepted.end and accepted.start < result.end
                for accepted in selected
            ):
                continue
            selected.append(result)
        return sorted(selected, key=lambda item: item.start)

    def redact_text(
        self,
        text: str,
        *,
        excluded_tokens: Optional[Set[str]] = None,
    ) -> Dict[str, Any]:
        """Return masked text and entity metadata without retaining raw PHI values."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text:
            return {
                "redacted_text": "",
                "entities_masked": [],
                "phi_detected_count": 0,
            }

        results = self.analyzer.analyze(
            text=text,
            entities=list(_REDACTIONS),
            language="en",
        )
        excluded = {token.casefold() for token in excluded_tokens or set()}
        vital_spans = [
            match.span()
            for pattern in _CLINICAL_VITAL_PATTERNS
            for match in pattern.finditer(text)
        ]
        results = [
            result
            for result in results
            if text[result.start:result.end].casefold() not in excluded
            and not (
                result.entity_type == "DATE_TIME"
                and any(
                    result.start < end and start < result.end
                    for start, end in vital_spans
                )
            )
        ]
        results = self._select_non_overlapping(results)
        operators = {
            entity_type: OperatorConfig("replace", {"new_value": replacement})
            for entity_type, replacement in _REDACTIONS.items()
        }
        redacted = self.anonymizer.anonymize(
            text=text,
            analyzer_results=results,
            operators=operators,
        ).text
        entities_masked = [
            {
                "entity_type": result.entity_type,
                "start": result.start,
                "end": result.end,
                "score": float(result.score),
            }
            for result in results
        ]
        return {
            "redacted_text": redacted,
            "entities_masked": entities_masked,
            "phi_detected_count": len(entities_masked),
        }

    def evaluate_redaction_recall(
        self,
        test_cases: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Measure exact planted-entity recall without returning planted PHI values.

        Each case contains ``text`` and ``planted_phi``. Each planted item has
        ``entity_type`` and ``value`` keys (or explicit ``start``/``end`` offsets).
        """
        if not isinstance(test_cases, list):
            raise TypeError("test_cases must be a list of dictionaries")

        planted_count = 0
        detected_count = 0
        missed_entities: List[Dict[str, Any]] = []
        for case_index, case in enumerate(test_cases):
            if not isinstance(case, Mapping) or not isinstance(case.get("text"), str):
                raise ValueError(f"test_cases[{case_index}] must include string text")
            planted = case.get("planted_phi", case.get("expected_entities", []))
            if not isinstance(planted, list):
                raise ValueError(
                    f"test_cases[{case_index}].planted_phi must be a list"
                )

            redaction = self.redact_text(case["text"])
            detected = redaction["entities_masked"]
            for planted_item in planted:
                if isinstance(planted_item, str):
                    raise ValueError(
                        "Each planted_phi item must include entity_type and value"
                    )
                if not isinstance(planted_item, Mapping):
                    raise ValueError("Planted entities must be dictionaries")
                entity_type = _ENTITY_ALIASES.get(
                    str(planted_item.get("entity_type", "")).upper()
                )
                if entity_type is None:
                    raise ValueError("Planted entity has an unsupported entity_type")
                if "start" in planted_item and "end" in planted_item:
                    start, end = int(planted_item["start"]), int(planted_item["end"])
                else:
                    value = planted_item.get("value")
                    if not isinstance(value, str) or not value:
                        raise ValueError("Planted entity must include a non-empty value")
                    start = case["text"].casefold().find(value.casefold())
                    end = start + len(value) if start >= 0 else -1

                planted_count += 1
                if start >= 0 and any(
                    result["entity_type"] == entity_type
                    and result["start"] <= start
                    and result["end"] >= end
                    for result in detected
                ):
                    detected_count += 1
                else:
                    missed_entities.append(
                        {"case_index": case_index, "entity_type": entity_type}
                    )

        recall = (
            round(100.0 * detected_count / planted_count, 2)
            if planted_count
            else 100.0
        )
        return {
            "recall_percent": recall,
            "detected_count": detected_count,
            "planted_count": planted_count,
            "missed_entities": missed_entities,
        }


@lru_cache(maxsize=1)
def get_default_redactor() -> HybridPHIRedactor:
    """Return one initialized redactor for reuse across pipeline calls."""
    return HybridPHIRedactor()


def evaluate_redaction_recall(test_cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Convenience function for the cached local redactor's planted-PHI benchmark."""
    return get_default_redactor().evaluate_redaction_recall(test_cases)
