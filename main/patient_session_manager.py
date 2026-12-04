"""Gated patient onboarding, staged clinical ingestion, and coordinated save."""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field
from pydantic import model_validator

from mrn_utils import extract_spoken_mrn, normalize_mrn
from tier5_security.sqlite_ledger import SQLiteAppendOnlyLedger, patient_token


UNANCHORED_MESSAGE = (
    "I'm listening. Please scan wristband, speak the patient MRN, or enter it "
    "manually before charting."
)
_CLINICAL_SIGNAL = re.compile(
    r"\b(?:pain|vital|blood pressure|heart rate|spo2|temperature|"
    r"administer(?:ed|ing)?|medication|wound|alert|nausea|oxygen|"
    r"respiratory|assessment|dose|mg|ml|mmhg|bpm)\b|"
    r"\b\d{2,3}\s*/\s*\d{2,3}\b",
    re.IGNORECASE,
)
_MRN_TEXT = re.compile(
    r"\b(?:medical\s+record\s+number|m\s*r\s*n|mrn)\s*[:#-]?\s*"
    r"(?:is\s*)?(?:\d[\s-]*){4,}\b",
    re.IGNORECASE,
)
_MRN_TOKEN = re.compile(r"\bMRN[\s:#-]*\d{4,}\b", re.IGNORECASE)
_VITAL_FIELDS = {
    "heart_rate_bpm",
    "bp_systolic_mmhg",
    "bp_diastolic_mmhg",
    "spo2_percent",
    "respiratory_rate_bpm",
    "temperature_celsius",
}


class SessionUnanchoredError(RuntimeError):
    """Raised when clinical content is submitted without an anchored patient."""


class PatientSessionSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    nurse_id: str
    state: Literal["UNANCHORED", "ANCHORED", "SAVED", "ENDED"]
    patient_id: Optional[str] = None
    patient_name: Optional[str] = None
    encounter_id: Optional[str] = None
    staged_dart: dict[str, Any] = Field(default_factory=dict)
    staged_vision_vitals: dict[str, Any] = Field(default_factory=dict)
    offline_buffer_ids: list[str] = Field(default_factory=list)


class AnchorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    message: str
    session: PatientSessionSnapshot
    staged_dart: Optional[dict[str, Any]] = None


class VisionJobStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    session_id: str
    status: Literal["QUEUED", "PROCESSING", "COMPLETED", "FAILED"]
    message: Optional[str] = None
    patient_id: Optional[str] = None
    staged_vision_vitals: dict[str, Any] = Field(default_factory=dict)


class SaveReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tx_id: str
    sha256_hash: str
    patient_id: str
    encounter_id: str
    fhir_resource_ids: list[str]
    rag_chunks_indexed: int
    ledger_block_index: int


class IngestResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["STAGED"] = "STAGED"
    patient_id: str
    encounter_id: str
    transcript: str
    staged_dart: dict[str, Any]


class ManualAnchorRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1)
    nurse_id: str = Field(min_length=1)
    mrn: str = Field(min_length=1)
    encounter_type: Literal["INPATIENT", "OUTPATIENT"] = "INPATIENT"


class VerbalAnchorRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1)
    nurse_id: str = Field(min_length=1)
    audio_or_transcript: Optional[str] = None
    audio_base64: Optional[str] = None

    @model_validator(mode="after")
    def require_one_input(self) -> "VerbalAnchorRequest":
        if (self.audio_or_transcript is None) == (self.audio_base64 is None):
            raise ValueError("Provide exactly one of audio_or_transcript or audio_base64.")
        return self


class VisionQueueRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1)
    nurse_id: str = Field(min_length=1)
    image_path: Optional[str] = None
    image_base64: Optional[str] = None
    capture_type: Literal["AUTO", "WRISTBAND", "CHART"] = "AUTO"

    @model_validator(mode="after")
    def require_one_image(self) -> "VisionQueueRequest":
        if (self.image_path is None) == (self.image_base64 is None):
            raise ValueError("Provide exactly one of image_path or image_base64.")
        return self


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1)
    audio_or_text: Optional[str] = None
    audio_base64: Optional[str] = None

    @model_validator(mode="after")
    def require_one_input(self) -> "IngestRequest":
        if (self.audio_or_text is None) == (self.audio_base64 is None):
            raise ValueError("Provide exactly one of audio_or_text or audio_base64.")
        return self


class SaveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1)
    approved_dart_note: dict[str, Any]
    nurse_edits: Optional[dict[str, Any]] = None


class EndSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1)


@dataclass
class _PatientSession:
    session_id: str
    nurse_id: str
    state: str = "UNANCHORED"
    patient_id: Optional[str] = None
    patient_name: Optional[str] = None
    encounter_id: Optional[str] = None
    encounter_type: str = "INPATIENT"
    staged_dart: dict[str, Any] = field(default_factory=dict)
    staged_vision_vitals: dict[str, Any] = field(default_factory=dict)
    offline_buffer_ids: list[str] = field(default_factory=list)
    raw_sources: list[str] = field(default_factory=list, repr=False)
    save_receipt: Optional[SaveReceipt] = None


class PatientSessionOrchestrator:
    """Thread-safe ward session manager with explicit pre-save isolation."""

    def __init__(
        self,
        *,
        fhir_store: Any = None,
        ledger: Optional[SQLiteAppendOnlyLedger] = None,
        vault: Any = None,
        rag_index: Any = None,
        offline_edge_buffer: Any = None,
        dart_engine: Any = None,
        redactor: Any = None,
        mcp_tool_server: Any = None,
        shift_agent: Any = None,
        vision_processor: Optional[Callable[[Any], Mapping[str, Any]]] = None,
        auto_grant_demo_shift: Optional[bool] = None,
        demo_nurse_ids: Optional[Sequence[str]] = None,
        vision_workers: int = 1,
    ) -> None:
        if fhir_store is None:
            from tier4_orchestration.mock_fhir_server import get_default_fhir_store

            fhir_store = get_default_fhir_store()
        self.fhir_store = fhir_store
        store_ledger = getattr(fhir_store, "ledger", None)
        self.ledger = ledger or getattr(store_ledger, "sqlite_ledger", None)
        if self.ledger is None:
            if isinstance(store_ledger, SQLiteAppendOnlyLedger):
                self.ledger = store_ledger
            else:
                raise TypeError("A SQLiteAppendOnlyLedger is required.")
        if vault is None:
            from tier5_security.ledger_engine import OffChainEncryptedVault

            vault = OffChainEncryptedVault(getattr(store_ledger, "ledger_dir", None))
        self.vault = vault
        self.rag_index = rag_index
        self.offline_edge_buffer = offline_edge_buffer
        self.dart_engine = dart_engine
        self.redactor = redactor
        self.mcp_tool_server = mcp_tool_server
        self.shift_agent = shift_agent
        self.vision_processor = vision_processor
        self.auto_grant_demo_shift = (
            os.getenv("ANA_DEMO_AUTO_GRANT_SHIFT", "").lower()
            in {"1", "true", "yes"}
            if auto_grant_demo_shift is None
            else auto_grant_demo_shift
        )
        self.demo_nurse_ids = set(demo_nurse_ids or ())
        self._sessions: dict[str, _PatientSession] = {}
        self._vision_jobs: dict[str, dict[str, Any]] = {}
        self._temporary_demo_grants: set[tuple[str, str]] = set()
        self._lock = threading.RLock()
        self._vision_executor = ThreadPoolExecutor(
            max_workers=vision_workers,
            thread_name_prefix="ana-patient-vision",
        )

    def _session(self, session_id: str, nurse_id: Optional[str] = None) -> _PatientSession:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                if not nurse_id or not nurse_id.strip():
                    raise KeyError(f"Patient session {session_id!r} was not found.")
                session = _PatientSession(session_id=session_id, nurse_id=nurse_id)
                self._sessions[session_id] = session
            if nurse_id and session.nurse_id != nurse_id:
                raise PermissionError("The session belongs to a different nurse.")
            return session

    @staticmethod
    def _snapshot(session: _PatientSession) -> PatientSessionSnapshot:
        return PatientSessionSnapshot(
            session_id=session.session_id,
            nurse_id=session.nurse_id,
            state=session.state,
            patient_id=session.patient_id,
            patient_name=session.patient_name,
            encounter_id=session.encounter_id,
            staged_dart=session.staged_dart,
            staged_vision_vitals=session.staged_vision_vitals,
            offline_buffer_ids=session.offline_buffer_ids,
        )

    def get_session_state(
        self, session_id: str, nurse_id: Optional[str] = None
    ) -> PatientSessionSnapshot:
        return self._snapshot(self._session(session_id, nurse_id))

    def authorize_session(
        self, session_id: str, nurse_id: str, required_scope: str = "READ"
    ) -> None:
        session = self._session(session_id, nurse_id)
        if session.patient_id and not self.ledger.checkAccess(
            nurse_id,
            session.patient_id,
            required_scope=required_scope,
            log_audit=False,
        ):
            raise PermissionError("RBAC_DENIED")

    def _check_access(self, nurse_id: str, mrn: str) -> bool:
        allowed = self.ledger.checkAccess(
            nurse_id, mrn, required_scope="WRITE", log_audit=False
        )
        if (
            not allowed
            and self.auto_grant_demo_shift
            and (not self.demo_nurse_ids or nurse_id in self.demo_nurse_ids)
        ):
            self.ledger.grantTemporaryAccess(nurse_id, mrn, "WRITE")
            self._temporary_demo_grants.add((nurse_id, mrn))
            allowed = self.ledger.checkAccess(
                nurse_id, mrn, required_scope="WRITE", log_audit=False
            )
        return allowed

    def _patient_details(self, mrn: str) -> tuple[str, Optional[str]]:
        patient = self.fhir_store.get_patient(mrn)
        if patient.get("id") != mrn:
            raise KeyError(f"Patient {mrn!r} was not found.")
        names = patient.get("name") or []
        patient_name = None
        if names and isinstance(names[0], Mapping):
            patient_name = names[0].get("text")
        return str(patient["id"]), patient_name

    def _encounter_id(self, patient_id: str, visit_type: str) -> str:
        patient = self.fhir_store.get_patient(patient_id)
        for encounter in patient.get("encounters", []):
            if (
                encounter.get("status") == "ACTIVE"
                and encounter.get("visit_type", encounter.get("class", {}).get("code"))
                == visit_type
            ):
                return str(encounter["id"])
        return f"ENC-{uuid.uuid4().hex[:12].upper()}"

    def anchor_via_manual(
        self,
        session_id: str,
        nurse_id: str,
        mrn: str,
        encounter_type: str = "INPATIENT",
    ) -> AnchorResponse:
        normalized_mrn = normalize_mrn(mrn)
        if normalized_mrn is None:
            raise ValueError("mrn must be a valid MRN.")
        if encounter_type not in {"INPATIENT", "OUTPATIENT"}:
            raise ValueError("encounter_type must be INPATIENT or OUTPATIENT.")
        session = self._session(session_id, nurse_id)
        if not self._check_access(nurse_id, normalized_mrn):
            raise PermissionError("RBAC_DENIED")
        patient_id, patient_name = self._patient_details(normalized_mrn)
        encounter_id = self._encounter_id(patient_id, encounter_type)
        with self._lock:
            if session.state == "SAVED":
                raise ValueError("A saved session must be ended before re-anchoring.")
            if (
                session.state == "ANCHORED"
                and session.patient_id
                and (
                    session.patient_id != patient_id
                    or session.encounter_type != encounter_type
                )
            ):
                raise PermissionError(
                    "End the active patient session before changing patient or encounter."
                )
            session.patient_id = patient_id
            session.patient_name = patient_name
            session.encounter_id = encounter_id
            session.encounter_type = encounter_type
            session.state = "ANCHORED"
            self._merge_vision_vitals(session)
            snapshot = self._snapshot(session)
        return AnchorResponse(
            status="ANCHORED",
            message="Patient identity and write access verified. Charting is unlocked.",
            session=snapshot,
        )

    @staticmethod
    def _is_audio_path(value: Any) -> bool:
        if isinstance(value, os.PathLike):
            return True
        if not isinstance(value, str) or len(value) > 260 or "\n" in value:
            return False
        try:
            return Path(value).is_file()
        except OSError:
            return False

    @staticmethod
    def _transcribe_audio(value: Any) -> str:
        from tier1_perception.tier1_ingestion import (
            _resample_audio,
            load_audio_resilient,
            segment_speech_silero,
            transcribe_audio_samples,
        )

        temp_path: Optional[str] = None
        path: Any = value
        if isinstance(value, bytes):
            handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            try:
                handle.write(value)
                handle.flush()
                temp_path = handle.name
            finally:
                handle.close()
            path = temp_path
        try:
            samples, sample_rate = load_audio_resilient(path)
            samples = _resample_audio(samples, sample_rate)
            segmented, _ = segment_speech_silero(samples)
            if getattr(segmented, "size", 0) == 0:
                return ""
            return transcribe_audio_samples(segmented)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    @staticmethod
    def _remove_mrn_text(text: str, mrn: str) -> str:
        digits = mrn[3:]
        text = _MRN_TEXT.sub(" ", text)
        text = _MRN_TOKEN.sub(" ", text)
        return re.sub(rf"(?<!\d){re.escape(digits)}(?!\d)", " ", text)

    def anchor_via_verbal(
        self, session_id: str, nurse_id: str, audio_or_transcript: Any
    ) -> AnchorResponse:
        transcript = (
            self._transcribe_audio(audio_or_transcript)
            if isinstance(audio_or_transcript, bytes)
            or self._is_audio_path(audio_or_transcript)
            else str(audio_or_transcript or "")
        ).strip()
        session = self._session(session_id, nurse_id)
        mrn = normalize_mrn(transcript) or extract_spoken_mrn(transcript)
        clinical_signal = bool(_CLINICAL_SIGNAL.search(transcript))
        if mrn is None and len(transcript.split()) < 3 and not clinical_signal:
            return AnchorResponse(
                status="UNANCHORED_PROMPT",
                message=UNANCHORED_MESSAGE,
                session=self._snapshot(session),
            )
        if mrn is None:
            return AnchorResponse(
                status="UNANCHORED_PROMPT",
                message=UNANCHORED_MESSAGE,
                session=self._snapshot(session),
            )
        response = self.anchor_via_manual(session_id, nurse_id, mrn)
        clinical_remainder = self._remove_mrn_text(transcript, mrn).strip(" ,.;:-")
        if clinical_remainder and _CLINICAL_SIGNAL.search(clinical_remainder):
            staged = self.ingest_clinical_observation(
                session_id, clinical_remainder
            )
            response = AnchorResponse(
                status="ANCHORED",
                message=response.message,
                session=self.get_session_state(session_id),
                staged_dart=staged,
            )
        return response

    def enqueue_vision_capture(
        self,
        session_id: str,
        nurse_id: str,
        image_bytes_or_path: Any,
        capture_type: str = "AUTO",
    ) -> VisionJobStatus:
        if capture_type not in {"AUTO", "WRISTBAND", "CHART"}:
            raise ValueError("capture_type must be AUTO, WRISTBAND, or CHART.")
        session = self._session(session_id, nurse_id)
        if session.patient_id and not self.ledger.checkAccess(
            nurse_id, session.patient_id, required_scope="WRITE", log_audit=False
        ):
            raise PermissionError("RBAC_DENIED")
        if not isinstance(image_bytes_or_path, (str, bytes, os.PathLike)):
            raise TypeError("image_bytes_or_path must be image bytes or a file path.")
        job_id = uuid.uuid4().hex
        job = {
            "job_id": job_id,
            "session_id": session_id,
            "status": "QUEUED",
            "message": None,
            "patient_id": None,
            "staged_vision_vitals": {},
        }
        queued_response = VisionJobStatus.model_validate(job)
        with self._lock:
            self._vision_jobs[job_id] = job
        self._vision_executor.submit(
            self._run_vision_job,
            job_id,
            nurse_id,
            image_bytes_or_path,
            capture_type,
        )
        return queued_response

    def _default_vision_processor(self, image: Any) -> Mapping[str, Any]:
        from tier1_perception.visual_chart_pipeline import VisualChartPipeline

        pipeline = VisualChartPipeline()
        try:
            underlying_id = pipeline.submit_visual_chart_async(image)
            while True:
                result = pipeline.get_visual_chart_job(underlying_id)
                if result.get("status") != "PROCESSING":
                    if result.get("status") == "FAILED":
                        raise RuntimeError(result.get("message", "Vision processing failed."))
                    return result
                time.sleep(0.01)
        finally:
            pipeline.shutdown()

    @staticmethod
    def _extract_detected_mrn(result: Mapping[str, Any]) -> Optional[str]:
        candidates = [
            result.get("patient_id"),
            result.get("detected_mrn"),
            result.get("qr_mrn"),
        ]
        extraction = result.get("visual_extraction")
        if isinstance(extraction, Mapping):
            candidates.extend(
                (
                    extraction.get("detected_header_mrn"),
                    extraction.get("mrn"),
                    extraction.get("patient_id"),
                )
            )
        for candidate in candidates:
            normalized = normalize_mrn(str(candidate)) if candidate else None
            if normalized:
                return normalized
            if candidate and (spoken := extract_spoken_mrn(str(candidate))):
                return spoken
        return None

    @staticmethod
    def _vision_vitals(result: Mapping[str, Any]) -> dict[str, Any]:
        raw: Any = result.get("staged_vision_vitals") or result.get("ehr_flowsheet") or {}
        if not raw and isinstance(result.get("visual_extraction"), Mapping):
            raw = result["visual_extraction"].get("discrete_flowsheet", {})
        if not isinstance(raw, Mapping):
            return {}
        vitals: dict[str, Any] = {}
        for field_name in _VITAL_FIELDS:
            value = raw.get(field_name)
            if value is None:
                continue
            if isinstance(value, Mapping):
                scored = dict(value)
                confidence = float(scored.get("confidence", 0.75))
                scored["confidence"] = confidence
                scored["status"] = "GREEN" if confidence >= 0.85 else "RED"
                vitals[field_name] = scored
            else:
                vitals[field_name] = {
                    "value": value,
                    "confidence": 0.75,
                    "status": "RED",
                }
        return vitals

    def _run_vision_job(
        self,
        job_id: str,
        nurse_id: str,
        image: Any,
        capture_type: str,
    ) -> None:
        with self._lock:
            job = self._vision_jobs[job_id]
            job["status"] = "PROCESSING"
        try:
            processor = self.vision_processor or self._default_vision_processor
            result = processor(image)
            if not isinstance(result, Mapping):
                raise TypeError("Vision processor must return a mapping.")
            session_id = str(job["session_id"])
            detected_mrn = self._extract_detected_mrn(result)
            if detected_mrn and capture_type in {"AUTO", "WRISTBAND"}:
                self.anchor_via_manual(session_id, nurse_id, detected_mrn)
            vitals = self._vision_vitals(result)
            session = self._session(session_id, nurse_id)
            with self._lock:
                session.staged_vision_vitals.update(vitals)
                self._merge_vision_vitals(session)
                job.update(
                    {
                        "status": "COMPLETED",
                        "patient_id": session.patient_id,
                        "staged_vision_vitals": dict(vitals),
                    }
                )
        except Exception as error:
            with self._lock:
                self._vision_jobs[job_id].update(
                    {"status": "FAILED", "message": str(error)}
                )

    def get_vision_job_status(self, job_id: str) -> VisionJobStatus:
        with self._lock:
            job = self._vision_jobs.get(job_id)
            if job is None:
                raise KeyError(f"Vision job {job_id!r} was not found.")
            return VisionJobStatus.model_validate(job)

    def _get_redactor(self) -> Any:
        if self.redactor is None:
            from tier2_nlp.redaction_engine import get_default_redactor

            self.redactor = get_default_redactor()
        return self.redactor

    def _get_dart_engine(self) -> Any:
        if self.dart_engine is None:
            from tier2_nlp.dart_flowsheet_engine import DARTFlowsheetEngine

            self.dart_engine = DARTFlowsheetEngine(use_ollama=False)
        return self.dart_engine

    def _redact(self, text: str, session: _PatientSession) -> str:
        result = self._get_redactor().redact_text(text)
        redacted = str(result["redacted_text"])
        for value, replacement in (
            (session.patient_name, "<PERSON>"),
            (session.patient_id, "<MEDICAL_RECORD_NUMBER>"),
        ):
            if value:
                redacted = re.sub(
                    re.escape(value), replacement, redacted, flags=re.IGNORECASE
                )
        if session.patient_name:
            for name_part in session.patient_name.split():
                redacted = re.sub(
                    rf"\b{re.escape(name_part)}\b",
                    "<PERSON>",
                    redacted,
                    flags=re.IGNORECASE,
                )
        if session.patient_id and session.patient_id.upper().startswith("MRN"):
            mrn_digits = session.patient_id[3:]
            redacted = re.sub(
                rf"(?<!\d){re.escape(mrn_digits)}(?!\d)",
                "<MEDICAL_RECORD_NUMBER>",
                redacted,
            )
        redacted = _MRN_TEXT.sub("<MEDICAL_RECORD_NUMBER>", redacted)
        return _MRN_TOKEN.sub("<MEDICAL_RECORD_NUMBER>", redacted)

    def ingest_clinical_observation(
        self, session_id: str, audio_or_text: Any
    ) -> dict[str, Any]:
        _, dart = self.ingest_clinical_observation_with_transcript(
            session_id, audio_or_text
        )
        return dart

    def ingest_clinical_observation_with_transcript(
        self, session_id: str, audio_or_text: Any
    ) -> tuple[str, dict[str, Any]]:
        try:
            session = self._session(session_id)
        except KeyError as error:
            raise SessionUnanchoredError("SESSION_UNANCHORED") from error
        with self._lock:
            if session.state != "ANCHORED" or not session.patient_id:
                raise SessionUnanchoredError("SESSION_UNANCHORED")
            if isinstance(audio_or_text, bytes) or self._is_audio_path(audio_or_text):
                transcript = self._transcribe_audio(audio_or_text)
            else:
                transcript = str(audio_or_text or "")
            if not transcript.strip():
                raise ValueError("audio_or_text must contain clinical text or speech.")
            session.raw_sources.append(transcript)
            from tier2_nlp.verbal_rollback import resolve_verbal_rollbacks

            rollback = resolve_verbal_rollbacks(transcript)
            redacted = self._redact(rollback["cleaned_transcript"], session)
            dart = self._get_dart_engine().generate(redacted).model_dump(mode="json")
            session.staged_dart = dart
            self._merge_vision_vitals(session)
            return transcript, json.loads(json.dumps(session.staged_dart))

    def enqueue_offline_observation(
        self, session_id: str, audio_or_text: str
    ) -> dict[str, Any]:
        if self.offline_edge_buffer is None:
            raise RuntimeError("Offline capture requires an OfflineEdgeBuffer.")
        if not isinstance(audio_or_text, str) or not audio_or_text.strip():
            raise ValueError("Offline text must be a non-empty string.")
        session = self._session(session_id)
        if session.state != "ANCHORED" or not session.patient_id:
            raise SessionUnanchoredError("SESSION_UNANCHORED")
        draft = self.ingest_clinical_observation(session_id, audio_or_text)
        queued = self.offline_edge_buffer.enqueue_payload(
            audio_or_text.encode("utf-8"),
            patient_id=session.patient_id,
            modality="TEXT",
            anchor_method="VOICE_TRIGGER",
            metadata={"session_id": session_id, "text_encoding": "utf-8"},
            capture_timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )
        with self._lock:
            session.offline_buffer_ids.append(str(queued["queue_id"]))
        return {"queue_id": str(queued["queue_id"]), "staged_dart": draft}

    def _merge_vision_vitals(self, session: _PatientSession) -> None:
        if not session.staged_dart or not session.staged_vision_vitals:
            return
        flowsheet = session.staged_dart.setdefault("flowsheet_vitals", {})
        for field_name, value in session.staged_vision_vitals.items():
            flowsheet[field_name] = value
        session.staged_dart["requires_manual_flag"] = True
        session.staged_dart.setdefault("uncertain_fields", [])
        for field_name, value in session.staged_vision_vitals.items():
            if (
                isinstance(value, Mapping)
                and float(value.get("confidence", 0.0)) < 0.85
                and field_name not in session.staged_dart["uncertain_fields"]
            ):
                session.staged_dart["uncertain_fields"].append(field_name)
        confidences = [
            float(value["confidence"])
            for value in session.staged_vision_vitals.values()
            if isinstance(value, Mapping) and "confidence" in value
        ]
        if confidences:
            overall = float(session.staged_dart.get("overall_confidence", 0.0))
            overall = min(overall, min(confidences))
            session.staged_dart["overall_confidence"] = overall
            session.staged_dart["overall_badge"] = (
                "GREEN" if overall >= 0.85 else "RED"
            )
            if overall < 0.85:
                session.staged_dart["requires_manual_flag"] = True

    @staticmethod
    def _apply_edits(
        approved_dart_note: Mapping[str, Any],
        nurse_edits: Optional[Mapping[str, Any]],
    ) -> dict[str, Any]:
        approved = dict(approved_dart_note)
        if nurse_edits:
            approved.update(nurse_edits)
        approved["hitl_approved"] = True
        return approved

    @staticmethod
    def _dart_document(note: Mapping[str, Any]) -> str:
        sections: list[str] = []
        for category in ("data", "action", "response", "teaching"):
            values = note.get(category) or []
            lines = [
                str(item.get("text", ""))
                for item in values
                if isinstance(item, Mapping) and item.get("text")
            ]
            if lines:
                sections.append(f"{category.upper()}: " + " ".join(lines))
        vitals = note.get("flowsheet_vitals") or {}
        vital_lines = []
        for name, value in vitals.items():
            if name not in _VITAL_FIELDS or value is None:
                continue
            raw_value = value.get("value") if isinstance(value, Mapping) else value
            if raw_value is not None:
                vital_lines.append(f"{name}: {raw_value}")
        if vital_lines:
            sections.append("VITALS: " + "; ".join(vital_lines))
        return "\n".join(sections)

    def _get_rag_index(self) -> Any:
        if self.rag_index is None:
            from tier3_rag.dual_branch_index import get_default_dual_branch_index

            self.rag_index = get_default_dual_branch_index()
        return self.rag_index

    def _get_mcp_server(self) -> Any:
        if self.mcp_tool_server is None:
            from tier4_orchestration.mcp_tool_server import ClinicalMCPToolServer

            self.mcp_tool_server = ClinicalMCPToolServer(self.fhir_store)
        return self.mcp_tool_server

    def _get_shift_agent(self) -> Any:
        if self.shift_agent is None:
            from tier4_orchestration.langgraph_agent import NursingShiftAgent

            self.shift_agent = NursingShiftAgent()
        return self.shift_agent

    def _update_shift_memory(
        self,
        nurse_id: str,
        patient_id: str,
        patient_name: Optional[str],
        encounter_id: str,
        note: Mapping[str, Any],
    ) -> None:
        from langchain_core.messages import AIMessage

        agent = self._get_shift_agent()
        thread_id = f"{nurse_id}:{patient_id}"
        summary = self._redact(
            self._dart_document(note),
            _PatientSession(
                "", nurse_id, patient_id=patient_id, patient_name=patient_name
            ),
        )
        agent.graph.update_state(
            {"configurable": {"thread_id": thread_id}},
            {
                "patient_id": patient_id,
                "encounter_id": encounter_id,
                "nurse_id": nurse_id,
                "context_retrieval_summary": summary,
                "messages": [AIMessage(content=f"Saved approved nursing note: {summary}")],
            },
        )

    def save_and_commit_session(
        self,
        session_id: str,
        approved_dart_note: Mapping[str, Any],
        nurse_edits: Optional[Mapping[str, Any]] = None,
    ) -> SaveReceipt:
        session = self._session(session_id)
        tx_id = f"tx_{uuid.uuid4().hex}"
        with self._lock:
            if session.state == "SAVED" and session.save_receipt is not None:
                return session.save_receipt
            if session.state != "ANCHORED" or not session.patient_id:
                raise SessionUnanchoredError("SESSION_UNANCHORED")
            patient_id = session.patient_id
            encounter_id = session.encounter_id
            nurse_id = session.nurse_id
            patient_name = session.patient_name
            if not encounter_id:
                raise RuntimeError("Anchored session is missing an encounter ID.")
            base_note = dict(approved_dart_note)
            raw_flowsheet = base_note.get("flowsheet_vitals")
            if raw_flowsheet is None:
                flowsheet: dict[str, Any] = {}
            elif isinstance(raw_flowsheet, Mapping):
                flowsheet = dict(raw_flowsheet)
            else:
                raise ValueError("flowsheet_vitals must be an object.")
            for field_name, value in session.staged_vision_vitals.items():
                if flowsheet.get(field_name) is None:
                    flowsheet[field_name] = value
            base_note["flowsheet_vitals"] = flowsheet
            approved = self._apply_edits(base_note, nurse_edits)
            from tier2_nlp.dart_flowsheet_engine import DARTFlowsheetPayload

            validated = DARTFlowsheetPayload.model_validate(
                {key: value for key, value in approved.items() if key != "hitl_approved"}
            )
            approved.update(validated.model_dump(mode="json"))
            approved["hitl_approved"] = True
            self._flush_offline_chunks(session, tx_id)
            timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            vault_payload = {
                "patient_id": patient_id,
                "patient_name": patient_name,
                "encounter_id": encounter_id,
                "nurse_id": nurse_id,
                "approved_dart_note": approved,
                "source_transcripts": list(session.raw_sources),
                "timestamp_utc": timestamp,
            }
            redacted_document = self._redact(self._dart_document(approved), session)
            token = patient_token(patient_id)
            from tier3_rag.semantic_chunker import SemanticSectionChunker

            chunks = SemanticSectionChunker().chunk_clinical_document(
                redacted_document,
                patient_id=token,
                timestamp_utc=timestamp,
                source_type="APPROVED_DART",
            )
            for chunk in chunks:
                chunk["encounter_id"] = encounter_id
                chunk["metadata"] = {
                    "patient_id": token,
                    "encounter_id": encounter_id,
                    "timestamp_utc": timestamp,
                }
                sensitive_values = [patient_id, patient_id[3:]]
                if patient_name:
                    sensitive_values.extend(patient_name.split())
                if any(
                    re.search(
                        rf"\b{re.escape(value)}\b",
                        chunk["content"],
                        flags=re.IGNORECASE,
                    )
                    for value in sensitive_values
                    if value
                ):
                    raise ValueError("PHI redaction failed; refusing RAG indexing.")

        self.vault.store_payload(tx_id, vault_payload)
        rag_chunks_indexed = self._get_rag_index().add_chunks(chunks)
        self.fhir_store.start_encounter(
            patient_id, encounter_id, visit_type=session.encounter_type
        )
        if (nurse_id, patient_id) in self._temporary_demo_grants:
            self.fhir_store.grant_access(nurse_id, patient_id, "WRITE")
            self.ledger.revokeTemporaryAccess(nurse_id, patient_id)
        fhir_result = self._get_mcp_server().call_tool(
            "submit_flowsheet_entry",
            {
                "patient_id": patient_id,
                "encounter_id": encounter_id,
                "approved_payload": approved,
                "hitl_approved": True,
            },
            actor_id=nurse_id,
        )
        self._update_shift_memory(
            nurse_id, patient_id, patient_name, encounter_id, approved
        )
        ledger_block = self.ledger.logEvent(
            actor_id=nurse_id,
            patient_id=patient_id,
            action_type="HITL_DART_SAVED",
            offchain_payload=vault_payload,
            encounter_id=encounter_id,
            tx_id=tx_id,
        )
        fhir_resource_ids: list[str] = []
        for observation in fhir_result.get("observations", []):
            if isinstance(observation, Mapping) and observation.get("id"):
                fhir_resource_ids.append(str(observation["id"]))
        document = fhir_result.get("document_reference")
        if isinstance(document, Mapping) and document.get("id"):
            fhir_resource_ids.append(str(document["id"]))
        receipt = SaveReceipt(
            tx_id=tx_id,
            sha256_hash=str(ledger_block["payload_sha256"]),
            patient_id=patient_id,
            encounter_id=encounter_id,
            fhir_resource_ids=fhir_resource_ids,
            rag_chunks_indexed=rag_chunks_indexed,
            ledger_block_index=int(ledger_block["block_index"]),
        )
        with self._lock:
            session.state = "SAVED"
            session.save_receipt = receipt
            session.staged_dart = approved
            session.raw_sources.clear()
            session.offline_buffer_ids.clear()
            self._temporary_demo_grants.discard(
                (session.nurse_id, session.patient_id or "")
            )
        return receipt

    def _flush_offline_chunks(self, session: _PatientSession, tx_id: str) -> None:
        queue_ids = list(session.offline_buffer_ids)
        if not queue_ids:
            return
        if self.offline_edge_buffer is None:
            raise RuntimeError("Session has offline chunks but no OfflineEdgeBuffer.")

        def commit_edge_chunk(payload: bytes, metadata: Mapping[str, Any]) -> dict[str, str]:
            if metadata.get("id") not in queue_ids:
                raise RuntimeError("Offline queue returned a chunk from another session.")
            if metadata.get("patient_id") != session.patient_id:
                raise PermissionError("Offline chunk patient does not match the session.")
            if metadata.get("metadata", {}).get("session_id") != session.session_id:
                raise PermissionError("Offline chunk session does not match the session.")
            if not payload:
                raise ValueError("Offline edge chunk is empty.")
            return {"tx_id": tx_id}

        result = self.offline_edge_buffer.flush_queue(
            commit_edge_chunk,
            override_status=True,
            queue_ids=queue_ids,
        )
        if result.get("flushed_count") != len(queue_ids):
            raise RuntimeError(
                "Not all staged offline edge chunks were flushed for this session."
            )

    def end_patient_session(self, session_id: str) -> PatientSessionSnapshot:
        session = self._session(session_id)
        with self._lock:
            audit_patient_id = session.patient_id or session.session_id
            self.ledger.logEvent(
                actor_id=session.nurse_id,
                patient_id=audit_patient_id,
                action_type="PATIENT_SESSION_ENDED",
                offchain_payload={"session_id": session.session_id},
                encounter_id=session.encounter_id,
            )
            if session.patient_id:
                self.ledger.revokeTemporaryAccess(
                    session.nurse_id, session.patient_id
                )
                self._temporary_demo_grants.discard(
                    (session.nurse_id, session.patient_id)
                )
            session.state = "UNANCHORED"
            session.patient_id = None
            session.patient_name = None
            session.encounter_id = None
            session.staged_dart.clear()
            session.staged_vision_vitals.clear()
            session.offline_buffer_ids.clear()
            session.raw_sources.clear()
            session.encounter_type = "INPATIENT"
            session.save_receipt = None
            return self._snapshot(session)

    def shutdown(self, wait: bool = True) -> None:
        self._vision_executor.shutdown(wait=wait)


__all__ = [
    "AnchorResponse",
    "EndSessionRequest",
    "IngestResponse",
    "IngestRequest",
    "ManualAnchorRequest",
    "PatientSessionOrchestrator",
    "PatientSessionSnapshot",
    "SaveRequest",
    "SaveReceipt",
    "SessionUnanchoredError",
    "UNANCHORED_MESSAGE",
    "VerbalAnchorRequest",
    "VisionQueueRequest",
    "VisionJobStatus",
]
