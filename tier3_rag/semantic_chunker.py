"""Semantic section chunking for clinical notes and approved nursing payloads."""

import hashlib
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Pattern, Tuple

import pandas as pd


_HEADER_ALIASES: Dict[str, Tuple[str, ...]] = {
    "DATA": ("DATA",),
    "ACTION": ("ACTION",),
    "RESPONSE": ("RESPONSE",),
    "TEACHING": ("TEACHING",),
    "VITAL SIGNS": ("VITAL SIGNS", "VITALS"),
    "LABORATORY RESULTS": (
        "LABORATORY RESULTS",
        "LAB RESULTS",
        "LABS",
        "DIAGNOSTICS",
    ),
    "MEDICATIONS": ("MEDICATIONS", "MEDICATION RECORDS", "MEDS"),
    "PAST HISTORY": ("PAST HISTORY", "PAST MEDICAL HISTORY", "PMH"),
    "CHIEF COMPLAINT": ("CHIEF COMPLAINT", "ADMISSION REASON"),
    "HISTORY OF PRESENT ILLNESS": ("HISTORY OF PRESENT ILLNESS", "HPI"),
    "PHYSICAL EXAMINATION": ("PHYSICAL EXAMINATION", "PHYSICAL EXAM"),
    "ASSESSMENT AND PLAN": ("ASSESSMENT AND PLAN", "ASSESSMENT"),
    "DISCHARGE DIAGNOSIS": ("DISCHARGE DIAGNOSIS", "DISCHARGE SUMMARY"),
}


def _build_header_pattern() -> Pattern[str]:
    aliases = sorted(
        (
            (alias, section)
            for section, names in _HEADER_ALIASES.items()
            for alias in names
        ),
        key=lambda item: len(item[0]),
        reverse=True,
    )
    alternatives = "|".join(re.escape(alias) for alias, _ in aliases)
    return re.compile(
        rf"(?<![A-Z0-9])(?P<header>{alternatives})\s*[:\-]\s*",
        re.IGNORECASE,
    )


class SemanticSectionChunker:
    """Split clinical text at recognized headers without fixed-size windows."""

    HEADER_PATTERN = _build_header_pattern()
    HEADER_SECTIONS = {
        alias.casefold(): section
        for section, aliases in _HEADER_ALIASES.items()
        for alias in aliases
    }

    @staticmethod
    def _timestamp(timestamp_utc: Optional[str]) -> str:
        if timestamp_utc is None:
            value = datetime.now(timezone.utc)
        else:
            try:
                value = datetime.fromisoformat(timestamp_utc.replace("Z", "+00:00"))
            except (AttributeError, ValueError) as error:
                raise ValueError("timestamp_utc must be an ISO-8601 timestamp") from error
            if value.tzinfo is None:
                value = value.replace(tzinfo=timezone.utc)
            value = value.astimezone(timezone.utc)
        return value.isoformat().replace("+00:00", "Z")

    @staticmethod
    def _chunk_id(
        patient_id: str,
        section: str,
        content: str,
        timestamp_utc: str,
        source_type: str,
    ) -> str:
        identity = json.dumps(
            [patient_id, section, content, timestamp_utc, source_type],
            ensure_ascii=True,
            separators=(",", ":"),
        )
        return str(uuid.UUID(hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]))

    @classmethod
    def _make_chunk(
        cls,
        section: str,
        content: str,
        patient_id: str,
        timestamp_utc: str,
        source_type: str,
    ) -> Dict[str, str]:
        return {
            "chunk_id": cls._chunk_id(
                patient_id, section, content, timestamp_utc, source_type
            ),
            "patient_id": patient_id,
            "section": section,
            "content": content,
            "timestamp_utc": timestamp_utc,
            "source_type": source_type,
        }

    def chunk_clinical_document(
        self,
        text: str,
        patient_id: str,
        timestamp_utc: Optional[str] = None,
        source_type: str = "EHR_RECORD",
    ) -> List[Dict[str, str]]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not isinstance(patient_id, str) or not patient_id.strip():
            raise ValueError("patient_id must be a non-empty string")

        normalized_timestamp = self._timestamp(timestamp_utc)
        matches = list(self.HEADER_PATTERN.finditer(text))
        sections: List[Tuple[str, str]] = []
        if not matches:
            if text.strip():
                sections.append(("GENERAL NOTE", text.strip()))
        else:
            prefix = text[: matches[0].start()].strip()
            if prefix:
                sections.append(("GENERAL NOTE", prefix))
            for index, match in enumerate(matches):
                body_start = match.end()
                body_end = (
                    matches[index + 1].start()
                    if index + 1 < len(matches)
                    else len(text)
                )
                content = text[body_start:body_end].strip()
                if content:
                    section = self.HEADER_SECTIONS[match.group("header").casefold()]
                    sections.append((section, content))

        return [
            self._make_chunk(
                section,
                content,
                patient_id,
                normalized_timestamp,
                source_type,
            )
            for section, content in sections
        ]

    @staticmethod
    def _text_items(value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if not isinstance(value, (list, tuple)):
            value = [value]
        texts: List[str] = []
        for item in value:
            text = item.get("text") if isinstance(item, Mapping) else item
            if text is not None and str(text).strip():
                texts.append(str(text).strip())
        return texts

    @staticmethod
    def _vital_value(vitals: Mapping[str, Any], field: str) -> Optional[Any]:
        field_value = vitals.get(field)
        if isinstance(field_value, Mapping):
            return field_value.get("value")
        return field_value

    def chunk_approved_dart_note(
        self,
        dart_payload: dict,
        patient_id: str,
        timestamp_utc: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        if not isinstance(dart_payload, Mapping):
            raise TypeError("dart_payload must be a mapping")
        if not isinstance(patient_id, str) or not patient_id.strip():
            raise ValueError("patient_id must be a non-empty string")

        normalized_timestamp = self._timestamp(
            timestamp_utc or dart_payload.get("timestamp_utc")
        )
        sections = (
            ("DART_DATA", self._text_items(dart_payload.get("data"))),
            ("DART_ACTION", self._text_items(dart_payload.get("action"))),
            ("DART_RESPONSE", self._text_items(dart_payload.get("response"))),
            ("DART_TEACHING", self._text_items(dart_payload.get("teaching"))),
        )
        chunks = [
            self._make_chunk(
                section,
                "\n".join(items),
                patient_id,
                normalized_timestamp,
                "APPROVED_DART",
            )
            for section, items in sections
            if items
        ]

        vitals = dart_payload.get("flowsheet_vitals") or {}
        if not isinstance(vitals, Mapping):
            raise TypeError("flowsheet_vitals must be a mapping")
        systolic = self._vital_value(vitals, "bp_systolic_mmhg")
        diastolic = self._vital_value(vitals, "bp_diastolic_mmhg")
        vital_parts = []
        if systolic is not None and diastolic is not None:
            vital_parts.append(f"BP: {systolic}/{diastolic} mmHg")
        for field, label, suffix in (
            ("heart_rate_bpm", "HR", "bpm"),
            ("spo2_percent", "SpO2", "%"),
            ("respiratory_rate_bpm", "RR", "/min"),
            ("temperature_celsius", "Temp", "°C"),
        ):
            value = self._vital_value(vitals, field)
            if value is not None:
                vital_parts.append(f"{label}: {value}{suffix}")
        if vital_parts:
            chunks.append(
                self._make_chunk(
                    "FLOWSHEET_VITALS",
                    "; ".join(vital_parts),
                    patient_id,
                    normalized_timestamp,
                    "APPROVED_DART",
                )
            )
        return chunks


def load_mimic_records(csv_path: str, limit: int = 50) -> List[Dict[str, str]]:
    """Load and chunk a local MIMIC-style CSV when present; absent files are optional."""
    path = Path(csv_path)
    if not path.is_file():
        return []
    if limit < 0:
        raise ValueError("limit must not be negative")
    if limit == 0:
        return []

    records = pd.read_csv(path, nrows=limit)
    chunker = SemanticSectionChunker()
    chunks: List[Dict[str, str]] = []
    for row_number, row in records.iterrows():
        patient_value = row.get(
            "patient_id",
            row.get("subject_id", f"MIMIC_RECORD_{row_number}"),
        )
        if pd.isna(patient_value):
            patient_value = f"MIMIC_RECORD_{row_number}"
        patient_id = str(patient_value)
        text_value = row.get("text", row.get("TEXT"))
        if text_value is None or pd.isna(text_value):
            text_value = "\n".join(
                f"{column}: {value}"
                for column, value in row.items()
                if not pd.isna(value)
            )
        chunks.extend(
            chunker.chunk_clinical_document(
                str(text_value),
                patient_id=patient_id,
                source_type=f"MIMIC_RECORD_{row_number}",
            )
        )
    return chunks
