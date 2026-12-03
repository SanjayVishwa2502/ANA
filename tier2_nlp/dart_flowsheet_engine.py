"""Local Ollama DART and discrete EHR flowsheet extraction."""

import json
import logging
import os
import re
from functools import lru_cache
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import requests
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)


logger = logging.getLogger(__name__)
_OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"


class ScoredTextItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    status: Literal["GREEN", "RED"]

    @model_validator(mode="after")
    def validate_status(self) -> "ScoredTextItem":
        expected = "GREEN" if self.confidence >= 0.85 else "RED"
        if self.status != expected:
            raise ValueError("status must match the confidence threshold")
        return self


class ScoredVitalField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: Optional[Union[int, float]] = None
    confidence: float = Field(ge=0.0, le=1.0)
    status: Literal["GREEN", "RED"]

    @model_validator(mode="after")
    def validate_status(self) -> "ScoredVitalField":
        expected = "GREEN" if self.confidence >= 0.85 else "RED"
        if self.status != expected:
            raise ValueError("status must match the confidence threshold")
        return self


class EHRFlowsheetVitals(BaseModel):
    model_config = ConfigDict(extra="forbid")

    heart_rate_bpm: Optional[ScoredVitalField] = None
    bp_systolic_mmhg: Optional[ScoredVitalField] = None
    bp_diastolic_mmhg: Optional[ScoredVitalField] = None
    spo2_percent: Optional[ScoredVitalField] = None
    respiratory_rate_bpm: Optional[ScoredVitalField] = None
    temperature_celsius: Optional[ScoredVitalField] = None

    @model_validator(mode="after")
    def validate_vital_ranges(self) -> "EHRFlowsheetVitals":
        ranges = {
            "heart_rate_bpm": (0, 300),
            "bp_systolic_mmhg": (0, 300),
            "bp_diastolic_mmhg": (0, 200),
            "spo2_percent": (0, 100),
            "respiratory_rate_bpm": (0, 100),
            "temperature_celsius": (0, 50),
        }
        for field_name, (minimum, maximum) in ranges.items():
            vital = getattr(self, field_name)
            if vital is not None and vital.value is not None:
                if not minimum <= vital.value <= maximum:
                    raise ValueError(f"{field_name} is outside its valid range")
        return self


class DARTFlowsheetPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data: List[ScoredTextItem] = Field(default_factory=list)
    action: List[ScoredTextItem] = Field(default_factory=list)
    response: List[ScoredTextItem] = Field(default_factory=list)
    teaching: List[ScoredTextItem] = Field(default_factory=list)
    flowsheet_vitals: EHRFlowsheetVitals = Field(
        default_factory=EHRFlowsheetVitals
    )
    overall_confidence: float = Field(ge=0.0, le=1.0)
    overall_badge: Literal["GREEN", "RED"]
    uncertain_fields: List[str] = Field(default_factory=list)
    requires_manual_flag: bool


    @model_validator(mode="after")
    def validate_overall_badge(self) -> "DARTFlowsheetPayload":
        expected = "GREEN" if self.overall_confidence >= 0.85 else "RED"
        if self.overall_badge != expected:
            raise ValueError("overall_badge must match the confidence threshold")
        return self

    @property
    def confidence_score(self) -> float:
        return self.overall_confidence

    @property
    def confidence_badge(self) -> Literal["GREEN", "RED"]:
        return self.overall_badge


_SENTENCE_SPLIT = re.compile(
    r"(?<=[!?])\s+|(?<!\d)\.(?!\d)\s+(?=[A-Za-z<])|;\s+|\n+"
)
_DART_SIGNALS = {
    "data": re.compile(
        r"\b(?:patient\s+(?:reports?|states?|denies?|complains?|experienced)|"
        r"pain|symptom|nausea|dyspnea|dizziness|alert|oriented|"
        r"vitals?|blood pressure|heart rate|spo2|oxygen saturation|"
        r"respiratory rate|temperature|mmhg|bpm)\b",
        re.IGNORECASE,
    ),
    "action": re.compile(
        r"\b(?:administer(?:ed|ing)?|start(?:ed|ing)?|initiat(?:e|ed|ing)|"
        r"giv(?:e|en|ing)|appl(?:y|ied|ying)|plac(?:e|ed|ing)|"
        r"perform(?:ed|ing)?|order(?:ed|ing)?|discontinu(?:ed|ing)|"
        r"increas(?:ed|ing)|decreas(?:ed|ing)|insert(?:ed|ing)|"
        r"remov(?:e|ed|ing)|intervention|medication)\b",
        re.IGNORECASE,
    ),
    "response": re.compile(
        r"\b(?:response|tolerat(?:ed|ing)|improv(?:ed|ing)|worsen(?:ed|ing)|"
        r"reliev(?:ed|ing)|stable|unchanged|reassess(?:ed|ment|ing)?|"
        r"effective|ineffective|no adverse)\b",
        re.IGNORECASE,
    ),
    "teaching": re.compile(
        r"\b(?:teach(?:ing)?|taught|educat(?:e|ed|ion|ing)|instruct(?:ed|ions?|ing)?|"
        r"advis(?:e|ed|ing)|counsel(?:ed|ing)?|understands?|"
        r"verbalized understanding|follow[- ]?up|return precautions)\b",
        re.IGNORECASE,
    ),
}
_VITAL_PATTERNS: Dict[str, re.Pattern[str]] = {
    "heart_rate_bpm": re.compile(
        r"\b(?:heart\s*rate|HR|pulse)\s*(?:is|was|[:=])?\s*(\d{1,3})\s*(?:bpm)?\b",
        re.IGNORECASE,
    ),
    "blood_pressure": re.compile(
        r"\b(?:BP|blood pressure)\s*(?:is|was|[:=])?\s*"
        r"(\d{2,3})\s*(?:/|over)\s*(\d{2,3})\b",
        re.IGNORECASE,
    ),
    "bp_systolic_mmhg": re.compile(
        r"\bsystolic(?:\s+(?:BP|pressure))?\s*(?:is|was|[:=])?\s*(\d{2,3})\b",
        re.IGNORECASE,
    ),
    "bp_diastolic_mmhg": re.compile(
        r"\bdiastolic(?:\s+(?:BP|pressure))?\s*(?:is|was|[:=])?\s*(\d{2,3})\b",
        re.IGNORECASE,
    ),
    "spo2_percent": re.compile(
        r"\b(?:SpO2|O2\s*(?:sat(?:uration)?)?|oxygen\s+saturation)"
        r"\s*(?:is|was|[:=])?\s*(\d{1,3})\s*%?\b",
        re.IGNORECASE,
    ),
    "respiratory_rate_bpm": re.compile(
        r"\b(?:respiratory\s+rate|RR)\s*(?:is|was|[:=])?\s*(\d{1,3})\b",
        re.IGNORECASE,
    ),
    "temperature": re.compile(
        r"\b(?:temperature|temp)\s*(?:is|was|[:=])?\s*"
        r"(\d{2}(?:\.\d+)?)\s*°?\s*([CF])\b",
        re.IGNORECASE,
    ),
}


class DARTFlowsheetEngine:
    """Use local Ollama for extraction, with a content-derived local fallback."""

    def __init__(
        self,
        *,
        model: Optional[str] = None,
        use_ollama: bool = True,
        timeout: Tuple[float, float] = (2.0, 30.0),
    ) -> None:
        self.model = model or os.getenv("ANA_OLLAMA_MODEL", "qwen2.5:7b")
        self.use_ollama = use_ollama
        self.timeout = timeout

    def generate(
        self,
        redacted_text: str,
        *,
        force_low_confidence: bool = False,
    ) -> DARTFlowsheetPayload:
        if not isinstance(redacted_text, str):
            raise TypeError("redacted_text must be a string")

        draft: Optional[DARTFlowsheetPayload] = None
        if self.use_ollama:
            try:
                draft = self._extract_with_ollama(redacted_text)
            except (
                requests.RequestException,
                json.JSONDecodeError,
                KeyError,
                TypeError,
                ValidationError,
                ValueError,
            ) as error:
                logger.warning(
                    "Local Ollama extraction unavailable (%s); using local parser",
                    type(error).__name__,
                )
        if draft is None:
            draft = self._extract_with_rules(redacted_text)

        return self._finalize_payload(draft, force_low_confidence)

    def _extract_with_ollama(self, text: str) -> DARTFlowsheetPayload:
        response = requests.post(
            _OLLAMA_CHAT_URL,
            json={
                "model": self.model,
                "stream": False,
                "format": DARTFlowsheetPayload.model_json_schema(),
                "options": {"temperature": 0},
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Extract only facts explicitly stated in the redacted nursing "
                            "note. Do not infer, add treatment advice, or invent vitals. "
                            "Put clinically stated facts into DART arrays and numeric "
                            "vitals into flowsheet_vitals; use null for absent vitals. "
                            "For each extracted field, provide confidence from 0 to 1 "
                            "and status GREEN at confidence >= 0.85, otherwise RED. "
                            "Set overall_confidence to the mean extracted-field confidence "
                            "(or 0.20 when there are no extracted fields), set overall_badge "
                            "using the same threshold, list low-confidence fields in "
                            "uncertain_fields, and set requires_manual_flag when any field "
                            "requires review."
                        ),
                    },
                    {"role": "user", "content": text},
                ],
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        response_body = response.json()
        if response_body.get("error"):
            raise ValueError("Ollama returned an extraction error")
        content = response_body["message"]["content"]
        return DARTFlowsheetPayload.model_validate_json(content)

    @staticmethod
    def _scored_vital(value: Optional[Union[int, float]]) -> Optional[ScoredVitalField]:
        if value is None:
            return None
        confidence = 0.92
        return ScoredVitalField(
            value=value,
            confidence=confidence,
            status="GREEN",
        )

    @classmethod
    def _extract_vitals(cls, text: str) -> EHRFlowsheetVitals:
        values: Dict[str, Optional[ScoredVitalField]] = {
            "heart_rate_bpm": None,
            "bp_systolic_mmhg": None,
            "bp_diastolic_mmhg": None,
            "spo2_percent": None,
            "respiratory_rate_bpm": None,
            "temperature_celsius": None,
        }

        for field in (
            "heart_rate_bpm",
            "bp_systolic_mmhg",
            "bp_diastolic_mmhg",
            "spo2_percent",
            "respiratory_rate_bpm",
        ):
            match = _VITAL_PATTERNS[field].search(text)
            if match:
                values[field] = cls._scored_vital(int(match.group(1)))

        bp_match = _VITAL_PATTERNS["blood_pressure"].search(text)
        if bp_match:
            values["bp_systolic_mmhg"] = cls._scored_vital(int(bp_match.group(1)))
            values["bp_diastolic_mmhg"] = cls._scored_vital(int(bp_match.group(2)))

        temp_match = _VITAL_PATTERNS["temperature"].search(text)
        if temp_match:
            temperature = float(temp_match.group(1))
            if temp_match.group(2).upper() == "F":
                temperature = (temperature - 32.0) * 5.0 / 9.0
            values["temperature_celsius"] = cls._scored_vital(
                round(temperature, 1)
            )

        return EHRFlowsheetVitals(**values)

    @classmethod
    def _extract_with_rules(cls, text: str) -> DARTFlowsheetPayload:
        categorized: Dict[str, List[ScoredTextItem]] = {
            "data": [],
            "action": [],
            "response": [],
            "teaching": [],
        }
        sentences = [
            sentence.strip()
            for sentence in _SENTENCE_SPLIT.split(text)
            if sentence.strip()
        ]
        for sentence in sentences:
            for category, signal in _DART_SIGNALS.items():
                if signal.search(sentence) and sentence not in categorized[category]:
                    categorized[category].append(
                        ScoredTextItem(
                            text=sentence,
                            confidence=0.82,
                            status="RED",
                        )
                    )

        vitals = cls._extract_vitals(text)
        return DARTFlowsheetPayload(
            **categorized,
            flowsheet_vitals=vitals,
            overall_confidence=0.20,
            overall_badge="RED",
            requires_manual_flag=True,
        )

    @staticmethod
    def _finalize_payload(
        payload: DARTFlowsheetPayload,
        force_low_confidence: bool,
    ) -> DARTFlowsheetPayload:
        field_confidences: List[float] = []
        uncertain_fields = list(payload.uncertain_fields)
        for category in ("data", "action", "response", "teaching"):
            for index, item in enumerate(getattr(payload, category)):
                field_confidences.append(item.confidence)
                field_name = f"{category}[{index}]"
                if item.status == "RED" and field_name not in uncertain_fields:
                    uncertain_fields.append(field_name)
        for field_name, vital in payload.flowsheet_vitals:
            if vital is not None:
                field_confidences.append(vital.confidence)
                if vital.status == "RED" and field_name not in uncertain_fields:
                    uncertain_fields.append(field_name)

        confidence = (
            round(sum(field_confidences) / len(field_confidences), 2)
            if field_confidences
            else 0.20
        )
        if force_low_confidence:
            confidence = min(confidence, 0.68)
            uncertain_fields.append("overall_confidence")
        badge = "GREEN" if confidence >= 0.85 else "RED"
        return DARTFlowsheetPayload(
            **payload.model_dump(
                exclude={
                    "overall_confidence",
                    "overall_badge",
                    "uncertain_fields",
                    "requires_manual_flag",
                }
            ),
            overall_confidence=confidence,
            overall_badge=badge,
            uncertain_fields=uncertain_fields,
            requires_manual_flag=(
                payload.requires_manual_flag
                or bool(uncertain_fields)
                or badge == "RED"
            ),
        )


@lru_cache(maxsize=1)
def get_default_dart_flowsheet_engine() -> DARTFlowsheetEngine:
    """Return the process-wide local Ollama and rule-parser engine."""
    return DARTFlowsheetEngine()


def generate_dart_flowsheet(
    redacted_text: str,
    *,
    force_low_confidence: bool = False,
    use_ollama: bool = True,
) -> Dict[str, Any]:
    """Generate a validated DART/flowsheet payload using local inference only."""
    engine = (
        get_default_dart_flowsheet_engine()
        if use_ollama and not force_low_confidence
        else DARTFlowsheetEngine(use_ollama=use_ollama)
    )
    return engine.generate(
        redacted_text,
        force_low_confidence=force_low_confidence,
    ).model_dump()
