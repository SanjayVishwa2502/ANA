"""Asynchronous local-VLM ingestion for visual bedside charts."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

import requests

from mrn_utils import extract_spoken_mrn, normalize_mrn
from tier1_handoff import Tier1Handoff, validate_tier1_handoff
from tier1_perception.audio_pipeline import PatientContextAnchor
from tier1_perception.inference_gate import GPU_INFERENCE_LOCK

VisualInput = Union[str, os.PathLike[str], bytes]
MockVLMResponse = Union[Mapping[str, Any], Callable[[bytes], Mapping[str, Any]]]
QRDetector = Callable[[bytes], Optional[str]]
VLMExtractor = Callable[..., Dict[str, Any]]
ChartCompletionCallback = Callable[[Dict[str, Any]], Dict[str, Any]]

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
_MAX_IMAGE_DIMENSION = 1920
_PDF_RENDER_SCALE = 3.0
_OLLAMA_URL = os.environ.get(
    "ANA_OLLAMA_CHAT_URL",
    "http://localhost:11434/api/chat",
)
_DEFAULT_MODEL = "qwen2.5vl:3b"
_DEFAULT_FALLBACK_MODELS: tuple[str, ...] = ()
_MAX_PENDING_JOBS = max(1, int(os.environ.get("ANA_VISUAL_MAX_PENDING_JOBS", "16")))
_JOB_RETENTION_SECONDS = 24 * 60 * 60

_FLOWSHEET_FIELDS = (
    "heart_rate_bpm",
    "bp_systolic_mmhg",
    "bp_diastolic_mmhg",
    "spo2_percent",
    "respiratory_rate_bpm",
    "temperature_celsius",
    "iv_drug_name",
    "iv_rate_ml_hr",
)
_FLOWSHEET_LABELS = {
    "heart_rate_bpm": "Heart rate",
    "bp_systolic_mmhg": "Systolic blood pressure",
    "bp_diastolic_mmhg": "Diastolic blood pressure",
    "spo2_percent": "SpO2",
    "respiratory_rate_bpm": "Respiratory rate",
    "temperature_celsius": "Temperature",
    "iv_drug_name": "IV drug",
    "iv_rate_ml_hr": "IV rate",
}
_FLOWSHEET_UNITS = {
    "heart_rate_bpm": "bpm",
    "bp_systolic_mmhg": "mmHg",
    "bp_diastolic_mmhg": "mmHg",
    "spo2_percent": "%",
    "respiratory_rate_bpm": "breaths/min",
    "temperature_celsius": "°C",
    "iv_rate_ml_hr": "mL/hr",
}
_JOB_EXECUTOR = ThreadPoolExecutor(
    max_workers=1,
    thread_name_prefix="ana-visual-chart",
)


def _pil_image_module() -> Any:
    try:
        from PIL import Image
    except ImportError as error:
        raise RuntimeError(
            "Visual image processing requires Pillow. Install the project requirements."
        ) from error
    return Image


def _decode_image_bytes(raw: bytes) -> bytes:
    Image = _pil_image_module()
    try:
        with Image.open(io.BytesIO(raw)) as source:
            if source.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError(f"Unsupported visual image format: {source.format}.")
            image = source.convert("RGB")
            if max(image.size) > _MAX_IMAGE_DIMENSION:
                ratio = _MAX_IMAGE_DIMENSION / max(image.size)
                resized = (
                    max(1, round(image.width * ratio)),
                    max(1, round(image.height * ratio)),
                )
                resampling = getattr(Image, "Resampling", Image).LANCZOS
                image = image.resize(resized, resampling)
            output = io.BytesIO()
            image.save(output, format="PNG", optimize=True)
            return output.getvalue()
    except (OSError, ValueError) as error:
        raise ValueError(f"Unable to read visual image: {error}") from error


def _read_visual_source(source: VisualInput) -> tuple[bytes, str]:
    if isinstance(source, bytes):
        return source, ""
    if isinstance(source, os.PathLike):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Visual chart file not found: {path}")
        return path.read_bytes(), path.suffix.lower()
    if isinstance(source, str):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Visual chart file not found: {path}")
        return path.read_bytes(), path.suffix.lower()
    raise TypeError("Visual input must be an image/PDF path or bytes.")


def preprocess_visual_input(
    visual_input: Union[VisualInput, Sequence[VisualInput]],
) -> List[bytes]:
    """Return visual inputs as bounded-size PNG page images for local VLM use."""
    inputs = (
        [visual_input]
        if isinstance(visual_input, (str, os.PathLike, bytes))
        else list(visual_input)
    )
    if not inputs:
        raise ValueError("At least one image or PDF chart is required.")

    pages: List[bytes] = []
    _pil_image_module()
    for source in inputs:
        raw, suffix = _read_visual_source(source)
        is_pdf = suffix == ".pdf" or raw.startswith(b"%PDF-")
        if is_pdf:
            try:
                import pymupdf as fitz
            except ImportError as error:
                raise RuntimeError(
                    "PDF chart input requires PyMuPDF. Install the 'PyMuPDF' package."
                ) from error
            try:
                document = fitz.open(stream=raw, filetype="pdf")
                with document:
                    for page in document:
                        pixmap = page.get_pixmap(
                            matrix=fitz.Matrix(_PDF_RENDER_SCALE, _PDF_RENDER_SCALE),
                            alpha=False,
                        )
                        png = pixmap.tobytes("png")
                        pages.append(_decode_image_bytes(png))
            except Exception as error:
                if isinstance(error, RuntimeError):
                    raise
                raise ValueError(f"Unable to render PDF chart pages: {error}") from error
            continue

        if suffix and suffix not in _IMAGE_SUFFIXES:
            raise ValueError(
                "Visual chart files must use .jpg, .jpeg, .png, .webp, or .pdf."
            )
        try:
            pages.append(_decode_image_bytes(raw))
        except ValueError:
            raise
        except Exception as error:
            raise ValueError(f"Unable to decode visual chart image: {error}") from error

    if not pages:
        raise ValueError("The PDF contains no pages or the visual input is empty.")
    return pages


def _prompt_for_chart() -> str:
    example = {
        "chart_type": "VITAL_MONITOR",
        "detected_header_mrn": None,
        "discrete_flowsheet": {
            "heart_rate_bpm": None,
            "bp_systolic_mmhg": None,
            "bp_diastolic_mmhg": None,
            "spo2_percent": None,
            "respiratory_rate_bpm": None,
            "temperature_celsius": None,
            "iv_drug_name": None,
            "iv_rate_ml_hr": None,
        },
        "clinical_observation_summary": "Visible readings summarized factually.",
        "field_confidence": 0.0,
        "low_confidence_fields": [],
    }
    return (
        "Extract only clearly visible, explicit readings from this bedside clinical chart. "
        "Do not infer missing values, invent treatments, diagnose, or add patient names to the "
        "summary. Preserve uncertain or illegible fields as null and list them in "
        "low_confidence_fields. Read vital-sign monitors, IV pump displays, printed or "
        "handwritten nursing flowsheets, and lab PDFs. Return one JSON object only with exactly "
        "the keys and nesting shown in this example. chart_type must be one of "
        "VITAL_MONITOR, IV_PUMP, HANDWRITTEN_FLOWSHEET, or LAB_PDF. Integer fields must be "
        "integers or null; temperature_celsius and iv_rate_ml_hr must be numbers or null; "
        "iv_drug_name and detected_header_mrn must be strings or null; field_confidence must "
        "be a number in [0, 1]; low_confidence_fields must be an array of strings.\n"
        f"{json.dumps(example, ensure_ascii=True)}"
    )


def _validate_extraction(value: Mapping[str, Any]) -> Dict[str, Any]:
    required = {
        "chart_type",
        "detected_header_mrn",
        "discrete_flowsheet",
        "clinical_observation_summary",
        "field_confidence",
        "low_confidence_fields",
    }
    if set(value) != required:
        raise ValueError("Qwen-VL response must contain exactly the required chart fields.")

    chart_type = value["chart_type"]
    allowed_chart_types = {
        "VITAL_MONITOR",
        "IV_PUMP",
        "HANDWRITTEN_FLOWSHEET",
        "LAB_PDF",
    }
    if not isinstance(chart_type, str) or chart_type not in allowed_chart_types:
        raise ValueError("chart_type is not one of the supported chart categories.")

    header = value["detected_header_mrn"]
    if header is not None and not isinstance(header, str):
        raise ValueError("detected_header_mrn must be text or null.")
    flowsheet = value["discrete_flowsheet"]
    if not isinstance(flowsheet, Mapping) or set(flowsheet) != set(_FLOWSHEET_FIELDS):
        raise ValueError("discrete_flowsheet must contain exactly the eight supported fields.")

    normalized_flowsheet: Dict[str, Any] = {}
    integer_fields = {
        "heart_rate_bpm",
        "bp_systolic_mmhg",
        "bp_diastolic_mmhg",
        "spo2_percent",
        "respiratory_rate_bpm",
    }
    float_fields = {"temperature_celsius", "iv_rate_ml_hr"}
    for field in _FLOWSHEET_FIELDS:
        field_value = flowsheet[field]
        if field_value is None:
            normalized_flowsheet[field] = None
        elif field in integer_fields:
            if isinstance(field_value, bool) or not isinstance(field_value, int):
                raise ValueError(f"{field} must be an integer or null.")
            normalized_flowsheet[field] = field_value
        elif field in float_fields:
            if isinstance(field_value, bool) or not isinstance(field_value, (int, float)):
                raise ValueError(f"{field} must be a number or null.")
            normalized_flowsheet[field] = float(field_value)
        else:
            if not isinstance(field_value, str):
                raise ValueError(f"{field} must be text or null.")
            normalized_flowsheet[field] = field_value.strip() or None

    summary = value["clinical_observation_summary"]
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("clinical_observation_summary must be a non-empty sentence.")
    confidence = value["field_confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("field_confidence must be a number from 0.0 to 1.0.")
    confidence = float(confidence)
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("field_confidence must be a number from 0.0 to 1.0.")
    low_confidence_fields = value["low_confidence_fields"]
    if (
        not isinstance(low_confidence_fields, list)
        or any(not isinstance(field, str) for field in low_confidence_fields)
    ):
        raise ValueError("low_confidence_fields must be a list of strings.")

    return {
        "chart_type": chart_type,
        "detected_header_mrn": header.strip() if header else None,
        "discrete_flowsheet": normalized_flowsheet,
        "clinical_observation_summary": summary.strip(),
        "field_confidence": confidence,
        "low_confidence_fields": list(low_confidence_fields),
    }


def _image_as_bytes(image: Union[bytes, os.PathLike[str], str]) -> bytes:
    if isinstance(image, bytes):
        return image
    raw, _ = _read_visual_source(image)
    return raw


def extract_chart_with_qwen_vl(
    image: Union[bytes, os.PathLike[str], str],
    *,
    model: Optional[str] = None,
    fallback_models: Optional[Sequence[str]] = None,
    ollama_url: Optional[str] = None,
    mock_vlm_response: Optional[MockVLMResponse] = None,
    timeout_seconds: float = 120.0,
) -> Dict[str, Any]:
    """Extract one chart page with local Ollama Qwen-VL and validate its JSON."""
    image_bytes = _image_as_bytes(image)
    selected_model = model or os.environ.get("ANA_QWEN_VL_MODEL", _DEFAULT_MODEL)
    if fallback_models is None:
        configured_fallbacks = os.environ.get("ANA_QWEN_VL_FALLBACK_MODELS")
        models = (
            tuple(item.strip() for item in configured_fallbacks.split(",") if item.strip())
            if configured_fallbacks
            else _DEFAULT_FALLBACK_MODELS
        )
    else:
        models = tuple(fallback_models)
    model_candidates = tuple(dict.fromkeys((selected_model, *models)))
    endpoint = ollama_url or _OLLAMA_URL
    encoded_image = base64.b64encode(image_bytes).decode("ascii")
    failures: List[str] = []

    for candidate in model_candidates:
        try:
            with GPU_INFERENCE_LOCK:
                response = requests.post(
                    endpoint,
                    json={
                        "model": candidate,
                        "messages": [
                            {
                                "role": "user",
                                "content": _prompt_for_chart(),
                                "images": [encoded_image],
                            }
                        ],
                        "format": "json",
                        "options": {"temperature": 0.0},
                        "stream": False,
                    },
                    timeout=(5.0, timeout_seconds),
                )
            response.raise_for_status()
            content = response.json()["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("Ollama returned a non-text message content.")
            return _validate_extraction(json.loads(content))
        except (requests.RequestException, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            failures.append(f"{candidate}: {error}")

    if mock_vlm_response is not None:
        mock_value = (
            mock_vlm_response(image_bytes)
            if callable(mock_vlm_response)
            else mock_vlm_response
        )
        return _validate_extraction(mock_value)

    raise RuntimeError(
        "Local Ollama Qwen-VL extraction failed for all configured models. "
        + "; ".join(failures)
    )


def _scan_image_for_mrn(image_bytes: bytes) -> Optional[str]:
    """Decode a QR/barcode from an image page and return a canonical MRN."""
    try:
        return PatientContextAnchor._decode_image_input(image_bytes)
    except RuntimeError as error:
        raise RuntimeError(
            "Camera QR/barcode scanning requires opencv-contrib-python-headless."
        ) from error


def _merge_page_extractions(extractions: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not extractions:
        raise ValueError("No chart pages were extracted.")
    merged = dict(extractions[0])
    flowsheet = dict(merged["discrete_flowsheet"])
    summaries = [merged["clinical_observation_summary"]]
    headers = [merged.get("detected_header_mrn")]
    low_confidence = list(merged["low_confidence_fields"])
    for extraction in extractions[1:]:
        for field, value in extraction["discrete_flowsheet"].items():
            if value is not None:
                flowsheet[field] = value
        summary = extraction["clinical_observation_summary"]
        if summary not in summaries:
            summaries.append(summary)
        headers.append(extraction.get("detected_header_mrn"))
        low_confidence.extend(extraction["low_confidence_fields"])
    merged["discrete_flowsheet"] = flowsheet
    merged["clinical_observation_summary"] = " ".join(summaries)
    merged["field_confidence"] = min(
        extraction["field_confidence"] for extraction in extractions
    )
    merged["low_confidence_fields"] = list(dict.fromkeys(low_confidence))
    normalized_headers = {
        mrn
        for header in headers
        if header and (mrn := (normalize_mrn(header) or extract_spoken_mrn(header)))
    }
    if len(normalized_headers) == 1:
        merged["detected_header_mrn"] = normalized_headers.pop()
    elif normalized_headers:
        merged["detected_header_mrn"] = None
        merged["conflicting_header_mrns"] = sorted(normalized_headers)
    else:
        merged["detected_header_mrn"] = None
    return merged


def _as_roster_mrn(anchor_session: PatientContextAnchor, value: Optional[str]) -> Optional[str]:
    normalized = normalize_mrn(value) or extract_spoken_mrn(value or "")
    if not normalized:
        return None
    return anchor_session._resolve_roster_patient(normalized)


def _make_mismatch(
    active_patient_id: Optional[str],
    detected_patient_id: Optional[str],
    *,
    extraction: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "status": "CONTEXT_MISMATCH_ALERT",
        "message": (
            f"Chart patient MRN {detected_patient_id or 'unknown'} does not match "
            f"the active patient MRN {active_patient_id or 'unknown'}. Processing halted."
        ),
        "active_patient_id": active_patient_id,
        "detected_patient_id": detected_patient_id,
        "visual_extraction": dict(extraction) if extraction is not None else None,
    }


def _clinical_text(extraction: Mapping[str, Any]) -> str:
    summary = str(extraction["clinical_observation_summary"]).strip()
    summary = re.sub(
        r"\b(?:MRN|medical\s+record\s+number)\s*[:#-]?\s*\d{4,}\b",
        "[identifier]",
        summary,
        flags=re.IGNORECASE,
    )
    header_mrn = normalize_mrn(extraction.get("detected_header_mrn")) or extract_spoken_mrn(
        extraction.get("detected_header_mrn") or ""
    )
    if header_mrn:
        summary = re.sub(
            rf"(?<!\d){re.escape(header_mrn[3:])}(?!\d)",
            "[identifier]",
            summary,
        )
    lines = [summary]
    if header_mrn:
        lines.append(f"Chart header MRN: {header_mrn}.")
    flowsheet = extraction["discrete_flowsheet"]
    for field in _FLOWSHEET_FIELDS:
        value = flowsheet[field]
        if value is None:
            continue
        label = _FLOWSHEET_LABELS[field]
        unit = _FLOWSHEET_UNITS.get(field)
        rendered = f"{value} {unit}" if unit else str(value)
        lines.append(f"{label}: {rendered}.")
    return "\n".join(lines)


def _run_tier2(
    extraction: Mapping[str, Any],
    handoff: Tier1Handoff,
) -> Dict[str, Any]:
    from tier2_nlp.dart_pipeline import format_to_dart_schema
    from tier2_nlp.redaction_pipeline import run_redaction

    redaction = run_redaction(handoff)
    needs_review = (
        extraction["field_confidence"] < 0.85
        or bool(extraction["low_confidence_fields"])
    )
    dart_note = format_to_dart_schema(
        redaction["scrubbed_text"],
        force_low_confidence=needs_review,
        tier1_handoff=handoff,
    )
    for field in _FLOWSHEET_FIELDS:
        value = extraction["discrete_flowsheet"][field]
        if value is None:
            continue
        unit = _FLOWSHEET_UNITS.get(field)
        rendered = f"{value} {unit}" if unit else str(value)
        data_item = f"{_FLOWSHEET_LABELS[field]}: {rendered}"
        if data_item not in dart_note["data"]:
            dart_note["data"].append(data_item)

    dart_note["confidence_score"] = min(
        dart_note["confidence_score"],
        extraction["field_confidence"],
    )
    badge = "GREEN" if dart_note["confidence_score"] >= 0.85 else "RED"
    dart_note["confidence_badge"] = badge
    dart_note["confidence_color"] = "Green" if badge == "GREEN" else "Red"
    flowsheet_vitals = dart_note.setdefault("flowsheet_vitals", {})
    for field in (
        "heart_rate_bpm",
        "bp_systolic_mmhg",
        "bp_diastolic_mmhg",
        "spo2_percent",
        "respiratory_rate_bpm",
        "temperature_celsius",
    ):
        value = extraction["discrete_flowsheet"][field]
        if value is not None:
            flowsheet_vitals[field] = value
    dart_note["requires_manual_flag"] = bool(
        dart_note["requires_manual_flag"]
        or badge == "RED"
        or extraction["low_confidence_fields"]
    )
    return {
        "redaction": redaction,
        "dart_note": dart_note,
        "ehr_flowsheet": dict(extraction["discrete_flowsheet"]),
    }


class VisualChartPipeline:
    """Bounded executor for visual chart jobs and patient-context checks."""

    def __init__(
        self,
        *,
        executor: Optional[ThreadPoolExecutor] = None,
        qr_detector: QRDetector = _scan_image_for_mrn,
        vlm_extractor: VLMExtractor = extract_chart_with_qwen_vl,
        max_pending_jobs: int = _MAX_PENDING_JOBS,
    ) -> None:
        if max_pending_jobs <= 0:
            raise ValueError("max_pending_jobs must be positive.")
        self._executor = executor or ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="ana-visual-chart",
        )
        self._capacity = threading.BoundedSemaphore(max_pending_jobs)
        self._qr_detector = qr_detector
        self._vlm_extractor = vlm_extractor
        self._jobs: Dict[str, Future[Dict[str, Any]]] = {}
        self._job_created_at: Dict[str, float] = {}
        self._lock = threading.RLock()

    def _prune_completed_jobs(self) -> None:
        cutoff = time.time() - _JOB_RETENTION_SECONDS
        expired = [
            job_id
            for job_id, created_at in self._job_created_at.items()
            if created_at < cutoff and self._jobs[job_id].done()
        ]
        for job_id in expired:
            self._jobs.pop(job_id, None)
            self._job_created_at.pop(job_id, None)

    def _submit(self, worker: Callable[..., Dict[str, Any]], *args: Any) -> str:
        if not self._capacity.acquire(blocking=False):
            raise RuntimeError(
                "Visual chart queue is full. Wait for a job to finish before submitting another."
            )
        job_id = uuid.uuid4().hex
        try:
            future = self._executor.submit(worker, *args)
        except Exception:
            self._capacity.release()
            raise
        future.add_done_callback(lambda _: self._capacity.release())
        with self._lock:
            self._prune_completed_jobs()
            self._jobs[job_id] = future
            self._job_created_at[job_id] = time.time()
        return job_id

    def submit_visual_chart_async(
        self,
        visual_input: Union[VisualInput, Sequence[VisualInput]],
        *,
        anchor_session: Optional[PatientContextAnchor] = None,
        selected_patient_id: Optional[str] = None,
        mock_vlm_response: Optional[MockVLMResponse] = None,
        completion_callback: Optional[ChartCompletionCallback] = None,
    ) -> str:
        """Schedule chart processing and return its job ID without waiting."""
        inputs = (
            (visual_input,)
            if isinstance(visual_input, (str, os.PathLike, bytes))
            else tuple(visual_input)
        )
        if not inputs:
            raise ValueError("At least one image or PDF chart is required.")
        session = anchor_session or PatientContextAnchor()
        return self._submit(
            self._process_visual_chart,
            inputs,
            session,
            selected_patient_id,
            mock_vlm_response,
            completion_callback,
        )

    def _process_visual_chart(
        self,
        inputs: Sequence[VisualInput],
        anchor_session: PatientContextAnchor,
        selected_patient_id: Optional[str],
        mock_vlm_response: Optional[MockVLMResponse],
        completion_callback: Optional[ChartCompletionCallback],
    ) -> Dict[str, Any]:
        pages = preprocess_visual_input(inputs)
        timestamp = datetime.now(timezone.utc).isoformat()
        anchor_session.process_input(
            selected_patient_id=selected_patient_id,
            current_time=datetime.now(timezone.utc).timestamp(),
            refresh_activity=False,
        )
        active_patient_id = anchor_session.active_patient_id
        qr_mrns = list(
            dict.fromkeys(
                normalized
                for page in pages
                if (mrn := self._qr_detector(page)) is not None
                and (normalized := (normalize_mrn(mrn) or extract_spoken_mrn(mrn)))
            )
        )

        if len(qr_mrns) > 1:
            return _make_mismatch(active_patient_id, ", ".join(qr_mrns))
        qr_mrn = qr_mrns[0] if qr_mrns else None
        if active_patient_id and qr_mrn and qr_mrn != active_patient_id:
            return _make_mismatch(active_patient_id, qr_mrn)

        if not active_patient_id and qr_mrn:
            roster_mrn = _as_roster_mrn(anchor_session, qr_mrn)
            if roster_mrn:
                anchor = anchor_session.process_input(
                    image_input=roster_mrn,
                    current_time=datetime.now(timezone.utc).timestamp(),
                    refresh_activity=False,
                )
                active_patient_id = anchor["active_patient_id"]
                anchor_session.anchor_method = "CAMERA_QR_SCAN"

        extractions = [
            self._vlm_extractor(
                page,
                mock_vlm_response=mock_vlm_response,
            )
            for page in pages
        ]
        extraction = _merge_page_extractions(extractions)
        conflicting_headers = extraction.get("conflicting_header_mrns", [])
        if conflicting_headers:
            return _make_mismatch(
                active_patient_id,
                ", ".join(conflicting_headers),
                extraction=extraction,
            )

        header_value = extraction.get("detected_header_mrn")
        detected_header_mrn = normalize_mrn(header_value) or extract_spoken_mrn(
            header_value or ""
        )
        if qr_mrn and detected_header_mrn and qr_mrn != detected_header_mrn:
            return _make_mismatch(
                active_patient_id or qr_mrn,
                detected_header_mrn,
                extraction=extraction,
            )
        if active_patient_id and detected_header_mrn and detected_header_mrn != active_patient_id:
            return _make_mismatch(
                active_patient_id,
                detected_header_mrn,
                extraction=extraction,
            )

        if not active_patient_id and detected_header_mrn:
            roster_mrn = _as_roster_mrn(anchor_session, detected_header_mrn)
            if roster_mrn:
                anchor = anchor_session.process_input(
                    selected_patient_id=roster_mrn,
                    current_time=datetime.now(timezone.utc).timestamp(),
                    refresh_activity=False,
                )
                active_patient_id = anchor["active_patient_id"]
                anchor_session.anchor_method = "CAMERA_HEADER_MRN"

        anchor_session.process_input(
            current_time=datetime.now(timezone.utc).timestamp(),
            refresh_activity=False,
        )
        current_patient_id = anchor_session.active_patient_id
        if (
            current_patient_id
            and active_patient_id
            and current_patient_id != active_patient_id
        ):
            return _make_mismatch(
                current_patient_id,
                active_patient_id,
                extraction=extraction,
            )
        if active_patient_id and not current_patient_id:
            qr_roster_mrn = _as_roster_mrn(anchor_session, qr_mrn)
            header_roster_mrn = _as_roster_mrn(anchor_session, detected_header_mrn)
            if qr_roster_mrn == active_patient_id:
                anchor = anchor_session.process_input(
                    image_input=qr_roster_mrn,
                    current_time=datetime.now(timezone.utc).timestamp(),
                    refresh_activity=False,
                )
                active_patient_id = anchor["active_patient_id"]
                anchor_session.anchor_method = "CAMERA_QR_SCAN"
            elif header_roster_mrn == active_patient_id:
                anchor = anchor_session.process_input(
                    selected_patient_id=header_roster_mrn,
                    current_time=datetime.now(timezone.utc).timestamp(),
                    refresh_activity=False,
                )
                active_patient_id = anchor["active_patient_id"]
                anchor_session.anchor_method = "CAMERA_HEADER_MRN"
            else:
                active_patient_id = None
        elif current_patient_id and not active_patient_id:
            return {
                "status": "PENDING_ANCHOR",
                "message": (
                    "Patient context changed while the chart was being processed. "
                    "Confirm the chart against the active bed before continuing."
                ),
                "job_timestamp": timestamp,
                "patient_context_anchor": {
                    "active_patient_id": current_patient_id,
                    "detected_header_mrn": detected_header_mrn,
                    "qr_mrn": qr_mrn,
                },
                "visual_extraction": extraction,
            }
        else:
            active_patient_id = current_patient_id

        if not active_patient_id:
            return {
                "status": "PENDING_ANCHOR",
                "message": (
                    "Chart extracted but not attached to a patient. Select a roster bed or "
                    "provide the matching MRN to continue."
                ),
                "job_timestamp": timestamp,
                "patient_context_anchor": {
                    "active_patient_id": None,
                    "detected_header_mrn": detected_header_mrn,
                    "qr_mrn": qr_mrn,
                },
                "visual_extraction": extraction,
            }

        refreshed_anchor = anchor_session.process_input(
            audio_transcript="Visual chart observation recorded.",
            current_time=datetime.now(timezone.utc).timestamp(),
            refresh_activity=True,
        )
        if refreshed_anchor.get("active_patient_id") != active_patient_id:
            return _make_mismatch(
                refreshed_anchor.get("active_patient_id"),
                active_patient_id,
                extraction=extraction,
            )
        result = self._finalize_extraction(
            extraction,
            active_patient_id,
            anchor_session.anchor_method or "ACTIVE_SESSION",
            timestamp,
            completion_callback,
        )
        return result

    def _finalize_extraction(
        self,
        extraction: Mapping[str, Any],
        patient_id: str,
        anchor_method: str,
        timestamp: str,
        completion_callback: Optional[ChartCompletionCallback] = None,
    ) -> Dict[str, Any]:
        raw_clinical_text = _clinical_text(extraction)
        handoff = validate_tier1_handoff(
            {
                "patient_id": patient_id,
                "source_modality": "VISUAL_CHART",
                "anchor_method": anchor_method,
                "raw_clinical_text": raw_clinical_text,
                "timestamp": timestamp,
                "offline_queued": False,
            }
        )
        tier2 = _run_tier2(extraction, handoff)
        result = {
            "status": "READY_FOR_REVIEW",
            "message": (
                "Chart extracted, redacted, and formatted for clinical review. "
                "Verify all visual readings before EHR entry."
            ),
            "patient_id": patient_id,
            "anchor_method": anchor_method,
            "visual_extraction": dict(extraction),
            "tier1_handoff": handoff,
            "redaction": tier2["redaction"],
            "dart_note": tier2["dart_note"],
            "ehr_flowsheet": tier2["ehr_flowsheet"],
        }
        if completion_callback is not None:
            downstream_result = completion_callback(result)
            if not isinstance(downstream_result, dict):
                raise TypeError("Visual completion callback must return a dictionary.")
            result["downstream_pipeline"] = downstream_result
        return result

    def get_visual_chart_job(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            future = self._jobs.get(job_id)
        if future is None:
            raise KeyError(f"Visual chart job not found: {job_id}")
        if not future.done():
            return {"job_id": job_id, "status": "PROCESSING"}
        try:
            result = future.result()
        except Exception as error:
            return {
                "job_id": job_id,
                "status": "FAILED",
                "message": str(error),
            }
        return {"job_id": job_id, **result}

    def shutdown(self, wait: bool = True) -> None:
        """Shut down this instance's worker pool, primarily for controlled tests."""
        self._executor.shutdown(wait=wait)

    def resume_pending_visual_job(
        self,
        job_id: str,
        selected_patient_id: str,
        *,
        anchor_session: PatientContextAnchor,
        completion_callback: Optional[ChartCompletionCallback] = None,
    ) -> str:
        """Resume an extracted pending chart after a nurse supplies a patient anchor."""
        pending = self.get_visual_chart_job(job_id)
        if pending["status"] == "PROCESSING":
            raise RuntimeError("Visual chart extraction is still running.")
        if pending["status"] != "PENDING_ANCHOR":
            raise ValueError("Only a PENDING_ANCHOR chart job can be resumed.")
        extraction = pending["visual_extraction"]
        detected_header = normalize_mrn(
            extraction.get("detected_header_mrn")
        ) or extract_spoken_mrn(extraction.get("detected_header_mrn") or "")
        selected_mrn = anchor_session._resolve_roster_patient(selected_patient_id)
        if selected_mrn is None:
            raise ValueError("Selected patient must match an entry in the ward roster.")
        if detected_header and detected_header != selected_mrn:
            return self._submit(
                lambda: _make_mismatch(
                    selected_mrn,
                    detected_header,
                    extraction=extraction,
                ),
            )
        anchor = anchor_session.process_input(
            selected_patient_id=selected_patient_id,
            current_time=datetime.now(timezone.utc).timestamp(),
            refresh_activity=False,
        )
        return self._submit(
            self._finalize_extraction,
            extraction,
            anchor["active_patient_id"] or selected_mrn,
            anchor["anchor_method"] or "ROSTER_TAP",
            datetime.now(timezone.utc).isoformat(),
            completion_callback,
        )


_DEFAULT_PIPELINE = VisualChartPipeline(
    executor=_JOB_EXECUTOR,
    max_pending_jobs=_MAX_PENDING_JOBS,
)


def submit_visual_chart_async(
    visual_input: Union[VisualInput, Sequence[VisualInput]],
    *,
    anchor_session: Optional[PatientContextAnchor] = None,
    selected_patient_id: Optional[str] = None,
    mock_vlm_response: Optional[MockVLMResponse] = None,
    completion_callback: Optional[ChartCompletionCallback] = None,
) -> str:
    return _DEFAULT_PIPELINE.submit_visual_chart_async(
        visual_input,
        anchor_session=anchor_session,
        selected_patient_id=selected_patient_id,
        mock_vlm_response=mock_vlm_response,
        completion_callback=completion_callback,
    )


def get_visual_chart_job(job_id: str) -> Dict[str, Any]:
    return _DEFAULT_PIPELINE.get_visual_chart_job(job_id)


def resume_pending_visual_job(
    job_id: str,
    selected_patient_id: str,
    *,
    anchor_session: PatientContextAnchor,
    completion_callback: Optional[ChartCompletionCallback] = None,
) -> str:
    return _DEFAULT_PIPELINE.resume_pending_visual_job(
        job_id,
        selected_patient_id,
        anchor_session=anchor_session,
        completion_callback=completion_callback,
    )


def mock_vlm_response(_: bytes) -> Dict[str, Any]:
    """Synthetic response for deterministic tests; never used automatically."""
    return {
        "chart_type": "VITAL_MONITOR",
        "detected_header_mrn": "MRN48291",
        "discrete_flowsheet": {
            "heart_rate_bpm": 135,
            "bp_systolic_mmhg": 165,
            "bp_diastolic_mmhg": 95,
            "spo2_percent": 89,
            "respiratory_rate_bpm": None,
            "temperature_celsius": None,
            "iv_drug_name": None,
            "iv_rate_ml_hr": None,
        },
        "clinical_observation_summary": (
            "Vital monitor displays heart rate 135 bpm, blood pressure 165/95 mmHg, "
            "and SpO2 89 percent."
        ),
        "field_confidence": 0.91,
        "low_confidence_fields": [],
    }


if __name__ == "__main__":
    from PIL import Image, ImageDraw, ImageFont

    sample = Image.new("RGB", (1100, 650), "black")
    draw = ImageDraw.Draw(sample)
    try:
        font = ImageFont.truetype("arial.ttf", 52)
    except OSError:
        font = ImageFont.load_default()
    for index, line in enumerate(
        ("HR: 135 bpm", "BP: 165/95", "SpO2: 89%", "MRN48291")
    ):
        draw.text((60, 55 + index * 125), line, fill="white", font=font)

    import tempfile

    def synthetic_extractor(image: bytes, **options: Any) -> Dict[str, Any]:
        fallback = options.get("mock_vlm_response")
        if callable(fallback):
            return fallback(image)
        return mock_vlm_response(image)

    with tempfile.TemporaryDirectory() as directory:
        image_path = Path(directory) / "synthetic_monitor.png"
        sample.save(image_path)
        pipeline = VisualChartPipeline(
            qr_detector=lambda _: "MRN48292",
            vlm_extractor=synthetic_extractor,
        )
        active_session = PatientContextAnchor()
        active_session.process_input(selected_patient_id="Bed 1")
        mismatch_job = pipeline.submit_visual_chart_async(
            image_path,
            anchor_session=active_session,
        )
        while pipeline.get_visual_chart_job(mismatch_job)["status"] == "PROCESSING":
            time.sleep(0.01)
        print("QR/MRN mismatch guardrail:")
        print(json.dumps(pipeline.get_visual_chart_job(mismatch_job), indent=2))

        normal_pipeline = VisualChartPipeline(
            qr_detector=lambda _: None,
            vlm_extractor=synthetic_extractor,
        )
        chart_job = normal_pipeline.submit_visual_chart_async(
            image_path,
        )
        while normal_pipeline.get_visual_chart_job(chart_job)["status"] == "PROCESSING":
            time.sleep(0.01)
        print("Async visual chart extraction and Tier 2 handoff:")
        print(json.dumps(normal_pipeline.get_visual_chart_job(chart_job), indent=2))
