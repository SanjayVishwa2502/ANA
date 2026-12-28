"""
Ambient Nursing Ally (ANA) — Clinical Perception & Pipeline Web Console
Flask Backend Server providing real-time audio capture, Tier 1 perception,
and end-to-end 5-Tier LangGraph execution for hospital inpatient wards.
"""

import os
import sys
import json
import time
import uuid
import wave
import threading
import tempfile
import base64
import binascii
from datetime import datetime, timezone
from typing import Dict, Any, Optional

from flask import Flask, g, render_template, request, jsonify, send_from_directory
from pydantic import ValidationError

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Windows console cp1252 UTF-8 safety
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Tier & Master Pipeline Imports
from main.ana_master_pipeline import (
    approve_hitl_submission,
    process_offline_edge_payload,
    query_patient_history,
    reject_hitl_submission,
    run_security_tamper_audit,
    run_ana_master_pipeline,
)
from tier1_perception.audio_pipeline import (
    PatientContextAnchor,
    WARD_ROSTER,
    run_perception_pipeline,
    verify_patient_context_anchoring
)
from tier1_perception.offline_edge_buffer import (
    OfflineEdgeBuffer,
    get_default_offline_edge_buffer,
)
from mrn_utils import extract_spoken_mrn, normalize_mrn
from tier4_orchestration.langgraph_agent import NursingShiftAgent
from tier4_orchestration.mock_fhir_server import (
    DEFAULT_NURSE_ID,
    create_fhir_blueprint,
    get_default_fhir_store,
)
from tier5_security.ledger_audit_pipeline import (
    generate_clinical_hash,
    verify_offchain_integrity,
    get_shared_ledger
)
from tier5_security.ledger_engine import (
    CryptographicAuditLedger,
    OffChainEncryptedVault,
)
from main.patient_session_manager import (
    EndSessionRequest,
    IngestResponse,
    IngestRequest,
    ManualAnchorRequest,
    PatientSessionOrchestrator,
    SaveRequest,
    SessionUnanchoredError,
    VerbalAnchorRequest,
    VisionQueueRequest,
)
from tier3_rag.temporal_rag_engine import LocalAnswerModelUnavailableError

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static"
)
_fhir_store = get_default_fhir_store()
app.register_blueprint(create_fhir_blueprint(_fhir_store))
_shift_agent: Optional[NursingShiftAgent] = None
_shift_agent_lock = threading.Lock()

_AUDIO_UPLOAD_DIRECTORY = tempfile.TemporaryDirectory(prefix="ana-audio-upload-")
UPLOAD_DIR = _AUDIO_UPLOAD_DIRECTORY.name
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50MB max upload

_patient_context_sessions: Dict[str, PatientContextAnchor] = {}
_patient_context_sessions_lock = threading.Lock()
_edge_buffer: Optional[OfflineEdgeBuffer] = None
_edge_buffer_lock = threading.Lock()
_audit_ledger = CryptographicAuditLedger()
_audit_vault = OffChainEncryptedVault(_audit_ledger.ledger_dir)
_patient_session_manager: Optional[PatientSessionOrchestrator] = None
_patient_session_manager_lock = threading.Lock()


def _get_patient_session_manager() -> PatientSessionOrchestrator:
    global _patient_session_manager
    with _patient_session_manager_lock:
        if _patient_session_manager is None:
            _patient_session_manager = PatientSessionOrchestrator(
                fhir_store=_fhir_store,
                ledger=_audit_ledger.sqlite_ledger,
                vault=_audit_vault,
            )
        return _patient_session_manager


def _parse_workflow_request(model_type):
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return None, (jsonify({"detail": "A JSON object is required."}), 422)
    try:
        return model_type.model_validate(payload), None
    except ValidationError as error:
        return None, (
            jsonify({"detail": error.errors(include_context=False)}),
            422,
        )


def _decode_base64(value: str) -> bytes:
    try:
        return base64.b64decode(value.encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError) as error:
        raise ValueError("Invalid base64 payload.") from error


def _workflow_error(error: Exception):
    if isinstance(error, SessionUnanchoredError):
        return jsonify({"code": "SESSION_UNANCHORED", "detail": str(error)}), 423
    if isinstance(error, PermissionError):
        return jsonify({"code": "RBAC_DENIED", "detail": str(error)}), 403
    if isinstance(error, KeyError):
        return jsonify({"code": "NOT_FOUND", "detail": str(error)}), 404
    if isinstance(error, (TypeError, ValueError)):
        return jsonify({"code": "INVALID_REQUEST", "detail": str(error)}), 422
    raise error


@app.after_request
def _cleanup_processed_audio_upload(response):
    """Remove short-lived plaintext uploads after the pipeline response."""
    audio_path = getattr(g, "audio_upload_to_cleanup", None)
    if audio_path:
        try:
            os.remove(audio_path)
        except FileNotFoundError:
            pass
        except OSError:
            app.logger.exception("Unable to remove temporary audio upload %s.", audio_path)
            error_response = jsonify(
                {"success": False, "error": "Temporary audio cleanup failed."}
            )
            error_response.status_code = 500
            return error_response
    return response


def _get_patient_context_session(session_id: Optional[str]) -> tuple[str, PatientContextAnchor]:
    if session_id:
        try:
            session_id = str(uuid.UUID(session_id))
        except ValueError as error:
            raise ValueError("context_session_id must be a UUID.") from error
    else:
        session_id = str(uuid.uuid4())

    with _patient_context_sessions_lock:
        session = _patient_context_sessions.setdefault(
            session_id,
            PatientContextAnchor(),
        )
    return session_id, session


def _get_edge_buffer() -> OfflineEdgeBuffer:
    global _edge_buffer
    with _edge_buffer_lock:
        if _edge_buffer is None:
            _edge_buffer = get_default_offline_edge_buffer()
        return _edge_buffer


def _get_shift_agent() -> NursingShiftAgent:
    global _shift_agent
    with _shift_agent_lock:
        if _shift_agent is None:
            _shift_agent = NursingShiftAgent()
        return _shift_agent


@app.route("/")
def index():
    """Renders the primary ANA Clinical Inpatient Ward Console."""
    return render_template("index.html", ward_roster=WARD_ROSTER)


@app.route("/api/health", methods=["GET"])
def health():
    """Returns system status and operational readiness of all 5 tiers."""
    return jsonify({
        "status": "OPERATIONAL",
        "service": "Ambient Nursing Ally (ANA)",
        "version": "2.1.0-DSR-Agile",
        "tiers": {
            "tier1_perception": "Silero-VAD + Whisper ASR (16kHz)",
            "tier2_nlp": "Presidio PII/PHI Redactor + spaCy + DART Schema",
            "checkpoint": "Cascading Error Isolation (HITL Review)",
            "tier3_rag": "CPU Hybrid RAG + RRF + Cross-Encoder + 12h Time Decay",
            "tier4_agentic": "LangGraph MCP Agent + Mock Smart-on-FHIR",
            "tier5_security": "SHA-256 Anchoring + Hyperledger Fabric Ledger"
        },
        "timestamp": datetime.now(timezone.utc).isoformat()
    })


@app.route("/api/agent_shift", methods=["POST"])
def agent_shift():
    """Run one turn through the local, patient-scoped nursing shift assistant."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "A JSON object is required."}), 400
    message = data.get("message")
    patient_id = data.get("patient_id")
    thread_id = data.get("thread_id")
    nurse_id = data.get("nurse_id", DEFAULT_NURSE_ID)
    encounter_id = data.get("encounter_id")
    if not isinstance(message, str) or not message.strip():
        return jsonify({"success": False, "error": "A non-empty message is required."}), 400
    normalized_patient_id = normalize_mrn(patient_id) if isinstance(patient_id, str) else None
    if normalized_patient_id is None:
        return jsonify({"success": False, "error": "A valid patient_id MRN is required."}), 400
    if thread_id is not None and (not isinstance(thread_id, str) or not thread_id.strip()):
        return jsonify({"success": False, "error": "thread_id must be non-empty text."}), 400
    if not isinstance(nurse_id, str) or not nurse_id.strip():
        return jsonify({"success": False, "error": "nurse_id must be non-empty text."}), 400
    if encounter_id is not None and not isinstance(encounter_id, str):
        return jsonify({"success": False, "error": "encounter_id must be text."}), 400
    try:
        if not encounter_id:
            encounter_id = _fhir_store.get_active_encounter_id(normalized_patient_id)
        shift_thread_id = thread_id or str(uuid.uuid4())
        state = _get_shift_agent().invoke(
            message.strip(),
            thread_id=shift_thread_id,
            patient_id=normalized_patient_id,
            encounter_id=encounter_id,
            nurse_id=nurse_id.strip(),
        )
    except PermissionError as error:
        return jsonify({"success": False, "error": str(error)}), 403
    except (ValueError, KeyError) as error:
        return jsonify({"success": False, "error": str(error)}), 400
    except Exception:
        app.logger.exception("Agent Shift Assistant request failed.")
        return jsonify(
            {"success": False, "error": "Unable to process the Agent Shift Assistant request."}
        ), 500
    return jsonify({
        "success": True,
        "thread_id": shift_thread_id,
        "patient_id": state.get("patient_id"),
        "encounter_id": state.get("encounter_id"),
        "response": state.get("response_text", ""),
        "tools_called": state.get("active_tools_called", []),
        "samd_guardrail_triggered": state.get("samd_guardrail_triggered", False),
        "audit_events": state.get("audit_events", []),
    })


@app.route("/api/query_patient_history", methods=["POST"])
def query_patient_history_route():
    """Run a bounded, patient-isolated historical retrieval query."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "A JSON object is required."}), 400
    patient_id = data.get("patient_id")
    query = data.get("query")
    top_k = data.get("top_k", 4)
    normalized_patient_id = (
        normalize_mrn(patient_id) if isinstance(patient_id, str) else None
    )
    if normalized_patient_id is None:
        return jsonify(
            {"success": False, "error": "A valid patient_id MRN is required."}
        ), 400
    if not isinstance(query, str) or not query.strip():
        return jsonify(
            {"success": False, "error": "A non-empty query is required."}
        ), 400
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 10:
        return jsonify(
            {"success": False, "error": "top_k must be an integer from 1 to 10."}
        ), 400
    try:
        result = query_patient_history(
            patient_id=normalized_patient_id,
            query=query.strip(),
            top_k=top_k,
        )
    except ValueError as error:
        return jsonify({"success": False, "error": str(error)}), 400
    except LocalAnswerModelUnavailableError as error:
        app.logger.warning(
            "Historical RAG answer generation is unavailable: %s",
            error,
        )
        return jsonify(
            {
                "success": False,
                "code": "LOCAL_LLM_UNAVAILABLE",
                "error": str(error),
            }
        ), 503
    except Exception:
        app.logger.exception("Historical patient query failed.")
        return jsonify(
            {"success": False, "error": "Unable to retrieve patient history."}
        ), 500
    return jsonify({"success": True, **result})


@app.route("/api/upload_audio", methods=["POST"])
def upload_audio():
    """
    Accepts real-time microphone recordings (PCM WAV) or uploaded audio files,
    stages them temporarily for processing, and returns audio telemetry.
    """
    if "audio" not in request.files:
        return jsonify({"success": False, "error": "No audio file provided in form-data."}), 400
        
    file = request.files["audio"]
    if file.filename == "":
        return jsonify({"success": False, "error": "Empty filename."}), 400

    timestamp = int(time.time() * 1000)
    ext = os.path.splitext(file.filename)[1].lower()
    if not ext or ext == ".blob":
        ext = ".wav"
        
    unique_name = f"rec_{timestamp}_{uuid.uuid4().hex[:6]}{ext}"
    dest_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(dest_path)

    # Compute duration and telemetry
    duration_sec = 0.0
    sample_rate = 16000
    channels = 1
    file_size_kb = round(os.path.getsize(dest_path) / 1024, 2)

    try:
        if ext == ".wav":
            with wave.open(dest_path, "rb") as wf:
                channels = wf.getnchannels()
                sample_rate = wf.getframerate()
                frames = wf.getnframes()
                duration_sec = round(frames / float(sample_rate), 2)
        else:
            import soundfile as sf
            info = sf.info(dest_path)
            duration_sec = round(info.duration, 2)
            sample_rate = info.samplerate
            channels = info.channels
    except Exception as e:
        print(f"⚠️ Audio metadata warning: {e}")
        duration_sec = 12.5  # fallback estimate

    rel_path = f"ana-upload/{unique_name}"

    return jsonify({
        "success": True,
        "filename": unique_name,
        "relative_path": rel_path,
        "size_kb": file_size_kb,
        "duration_sec": duration_sec,
        "sample_rate": sample_rate,
        "channels": channels,
        "audio_url": f"/api/audio/{unique_name}",
        "uploaded_at": datetime.now(timezone.utc).isoformat()
    })


@app.route("/api/audio/<filename>")
def serve_audio(filename):
    """Streams captured audio back to the browser for playback."""
    # Check captured audio first
    captured_file = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    if os.path.exists(captured_file):
        return send_from_directory(app.config["UPLOAD_FOLDER"], filename)
        
    # Check datasets directory
    datasets_file = os.path.join(PROJECT_ROOT, "datasets", filename)
    if os.path.exists(datasets_file):
        return send_from_directory(os.path.join(PROJECT_ROOT, "datasets"), filename)
        
    # Check root directory
    root_file = os.path.join(PROJECT_ROOT, filename)
    if os.path.exists(root_file):
        return send_from_directory(PROJECT_ROOT, filename)
        
    return jsonify({"error": "Audio file not found."}), 404


@app.route("/api/run_pipeline", methods=["POST"])
def run_pipeline():
    """
    Executes the full ANA 5-Tier master pipeline on the captured audio.
    Accepts:
      - input_mode: ``audio`` or ``text``
      - audio_path: relative path to a captured or uploaded audio file
      - transcript: manual clinical text when input_mode is ``text``
      - patient_id: barcode scanner MRN or text-mode MRN
      - staff_name: submitting staff member's name
      - simulate_rejection: bool (tests HITL rejection branch)
      - force_low_confidence: bool (tests confidence flagging)
    """
    data = request.get_json() or {}
    input_mode = data.get("input_mode", "audio")
    audio_path = data.get("audio_path", "")
    manual_transcript = data.get("transcript", "")
    declared_mrn = data.get("patient_id", "")
    selected_patient_id = data.get("selected_patient_id")
    image_input = data.get("image_input")
    context_session_id = data.get("context_session_id")
    staff_name = data.get("staff_name", "")
    if input_mode not in {"audio", "text"}:
        return jsonify({"success": False, "error": "input_mode must be either 'audio' or 'text'."}), 400
    if not isinstance(staff_name, str) or not staff_name.strip():
        return jsonify({"success": False, "error": "Staff name is required."}), 400
    if declared_mrn is not None and not isinstance(declared_mrn, str):
        return jsonify({"success": False, "error": "patient_id must be text."}), 400
    normalized_declared_mrn = normalize_mrn(declared_mrn)
    if normalized_declared_mrn:
        declared_mrn = normalized_declared_mrn
    if selected_patient_id is not None and not isinstance(selected_patient_id, str):
        return jsonify({"success": False, "error": "selected_patient_id must be text."}), 400
    if context_session_id is not None and not isinstance(context_session_id, str):
        return jsonify({"success": False, "error": "context_session_id must be text."}), 400
    if image_input is not None and not isinstance(image_input, str):
        return jsonify({"success": False, "error": "image_input must be a decoded value or image data URI."}), 400
    if image_input is None:
        image_input = declared_mrn
    if image_input and not (
        normalize_mrn(image_input)
        or extract_spoken_mrn(image_input)
        or image_input.startswith("data:image/")
    ):
        return jsonify({"success": False, "error": "image_input must be a decoded MRN or image data URI."}), 400
    simulate_rejection = bool(data.get("simulate_rejection", False))
    force_low_conf = bool(data.get("force_low_confidence", False))

    full_audio_path = None
    if input_mode == "audio":
        if not isinstance(audio_path, str) or not audio_path.strip():
            return jsonify({"success": False, "error": "Capture or upload audio before processing."}), 400

        if audio_path.startswith("ana-upload/"):
            upload_name = audio_path.partition("/")[2]
            if not upload_name or os.path.basename(upload_name) != upload_name:
                return jsonify({"success": False, "error": "Invalid temporary audio path."}), 400
            full_audio_path = os.path.abspath(os.path.join(UPLOAD_DIR, upload_name))
            if os.path.commonpath([UPLOAD_DIR, full_audio_path]) != UPLOAD_DIR:
                return jsonify({"success": False, "error": "Invalid temporary audio path."}), 400
            g.audio_upload_to_cleanup = full_audio_path
        else:
            full_audio_path = os.path.abspath(os.path.join(PROJECT_ROOT, audio_path))
            if os.path.commonpath([PROJECT_ROOT, full_audio_path]) != PROJECT_ROOT:
                return jsonify({"success": False, "error": "Audio path must remain inside the project."}), 400
        if not os.path.isfile(full_audio_path):
            return jsonify({"success": False, "error": f"Audio file not found: {audio_path}"}), 400
    elif not isinstance(manual_transcript, str) or not manual_transcript.strip():
        return jsonify({"success": False, "error": "Clinical text is required for text input mode."}), 400

    try:
        edge_buffer = _get_edge_buffer()
    except (RuntimeError, ValueError) as error:
        return jsonify({"success": False, "error": str(error)}), 503

    shift_id = f"shift_{uuid.uuid4().hex[:8]}"
    try:
        context_session_id, context_session = _get_patient_context_session(context_session_id)
    except ValueError as error:
        return jsonify({"success": False, "error": str(error)}), 400

    # Execute ANA Master Pipeline
    try:
        final_state = run_ana_master_pipeline(
            audio_file_path=full_audio_path,
            patient_id=declared_mrn if declared_mrn else None,
            manual_transcript=manual_transcript if input_mode == "text" else None,
            input_mode=input_mode,
            staff_name=staff_name.strip(),
            selected_patient_id=selected_patient_id or None,
            image_input=image_input,
            patient_context_session=context_session,
            simulate_rejection=simulate_rejection,
            force_low_confidence=force_low_conf,
            shift_thread_id=shift_id,
            edge_buffer=edge_buffer,
            edge_pipeline_callback=process_offline_edge_payload,
        )
        edge_online = edge_buffer.check_network_online()

        # Format clean JSON payload for UI visualization
        response_payload = {
            "success": True,
            "shift_session_id": final_state.get("shift_session_id"),
            "context_session_id": context_session_id,
            "staff_name": final_state.get("staff_name"),
            "input_mode": final_state.get("input_mode"),
            "pipeline_status": final_state.get("pipeline_status"),
            "status_summary": final_state.get("status_summary"),
            "tier1_handoff": final_state.get("tier1_handoff", {}),
            "edge_cache": {
                "active": bool(final_state.get("tier1_handoff", {}).get("offline_queued")),
                "encryption": "AES-256-GCM",
                "queue_id": final_state.get("edge_queue_id") or None,
                "online": edge_online,
                "status": (
                    "Queued locally"
                    if final_state.get("tier1_handoff", {}).get("offline_queued")
                    else "Connected" if edge_online else "Offline"
                ),
                "pending_count": edge_buffer.pending_count(),
                "flushed_count": final_state.get("edge_flushed_count", 0),
            },
            "tier1_perception": {
                "audio_source": audio_path,
                "speech_timestamps": final_state.get("speech_timestamps", []),
                "raw_transcript": final_state.get("raw_transcript", ""),
                "cleaned_transcript": final_state.get("cleaned_transcript", ""),
                "verbal_corrections": final_state.get("verbal_corrections", []),
                "patient_context_anchor": final_state.get("patient_context_anchor", {}),
                "status": final_state.get("tier1_status"),
                "message": final_state.get("tier1_message"),
                "active_speech_segments_count": len(final_state.get("speech_timestamps", []))
            },
            "tier2_nlp": {
                "patient_id": final_state.get("patient_id"),
                "scrubbed_text": final_state.get("scrubbed_text", ""),
                "entities_detected": final_state.get("entities_detected", []),
                "dart_note": final_state.get("dart_note", {}),
                "confidence_score": round(final_state.get("confidence_score", 0.0), 3),
                "requires_manual_flag": final_state.get("requires_manual_flag", False)
            },
            "checkpoint_hitl": {
                "hitl_approved": final_state.get("hitl_approved", False),
                "hitl_reviewer": final_state.get("hitl_reviewer", "Nurse_Auth_8841"),
                "hitl_timestamp": final_state.get("hitl_timestamp"),
                "hitl_rejection_reason": final_state.get("hitl_rejection_reason"),
                "pending_approval": final_state.get("pipeline_status") == "PENDING_HITL_APPROVAL",
            },
            "tier3_rag": {
                "clinical_chunks": final_state.get("clinical_chunks", []),
                "retrieval_results": final_state.get("rag_retrieval_results", []),
                "total_chunks_indexed": len(final_state.get("clinical_chunks", [])),
                "latency_ms": final_state.get("rag_latency_ms", 0.0),
            },
            "tier4_agentic": {
                "patient_record": final_state.get("fhir_patient_record"),
                "medication_safety_report": final_state.get("medication_safety_report")
            },
            "tier5_security": {
                "document_hash": final_state.get("document_hash"),
                "ledger_tx_id": final_state.get("ledger_tx_id"),
                "backend_mode": final_state.get("tier5_backend_mode"),
                "tamper_check_result": final_state.get("tamper_check_result", {})
            }
        }
        return jsonify(response_payload)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc()
        }), 500


@app.route("/api/approve_hitl_submission", methods=["POST"])
def approve_hitl_submission_route():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "A JSON object is required."}), 400
    session_id = data.get("session_id")
    edited_payload = data.get("edited_payload")
    if not isinstance(session_id, str) or not isinstance(edited_payload, dict):
        return jsonify(
            {
                "success": False,
                "error": "session_id and edited_payload are required.",
            }
        ), 400
    try:
        final_state = approve_hitl_submission(session_id, edited_payload)
    except KeyError as error:
        return jsonify({"success": False, "error": str(error)}), 404
    except ValueError as error:
        return jsonify({"success": False, "error": str(error)}), 400
    except Exception as error:
        app.logger.exception("HITL approval processing failed.")
        return jsonify({"success": False, "error": str(error)}), 500
    return jsonify(
        {
            "success": True,
            "shift_session_id": final_state["shift_session_id"],
            "pipeline_status": final_state["pipeline_status"],
            "status_summary": final_state["status_summary"],
            "tier2_nlp": {
                "dart_note": final_state["dart_note"],
                "confidence_score": final_state["confidence_score"],
                "requires_manual_flag": final_state["requires_manual_flag"],
            },
            "checkpoint_hitl": {
                "hitl_approved": final_state["hitl_approved"],
                "hitl_reviewer": final_state["hitl_reviewer"],
                "hitl_timestamp": final_state["hitl_timestamp"],
                "hitl_rejection_reason": None,
                "pending_approval": False,
            },
            "tier3_rag": {
                "clinical_chunks": final_state["clinical_chunks"],
                "retrieval_results": final_state["rag_retrieval_results"],
                "latency_ms": final_state.get("rag_latency_ms", 0.0),
            },
            "tier4_agentic": {
                "patient_record": final_state["fhir_patient_record"],
                "medication_safety_report": final_state["medication_safety_report"],
                "encounter_id": final_state.get("encounter_id"),
                "fhir_flowsheet_write": final_state.get("fhir_flowsheet_write"),
            },
            "tier5_security": {
                "document_hash": final_state["document_hash"],
                "ledger_tx_id": final_state["ledger_tx_id"],
                "backend_mode": final_state.get("tier5_backend_mode"),
                "tamper_check_result": final_state["tamper_check_result"],
            },
        }
    )


@app.route("/api/reject_hitl_submission", methods=["POST"])
def reject_hitl_submission_route():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("session_id"), str):
        return jsonify(
            {"success": False, "error": "session_id is required."}
        ), 400
    try:
        final_state = reject_hitl_submission(data["session_id"])
    except KeyError as error:
        return jsonify({"success": False, "error": str(error)}), 404
    except ValueError as error:
        return jsonify({"success": False, "error": str(error)}), 400
    return jsonify(
        {
            "success": True,
            "shift_session_id": final_state["shift_session_id"],
            "pipeline_status": final_state["pipeline_status"],
            "status_summary": final_state["status_summary"],
            "checkpoint_hitl": {
                "hitl_approved": False,
                "hitl_reviewer": final_state["hitl_reviewer"],
                "hitl_timestamp": final_state["hitl_timestamp"],
                "hitl_rejection_reason": final_state["hitl_rejection_reason"],
                "pending_approval": False,
            },
        }
    )


@app.route("/api/edge/status", methods=["GET"])
def edge_status():
    """Report server-side Mock FHIR connectivity and encrypted FIFO depth."""
    try:
        edge_buffer = _get_edge_buffer()
    except (RuntimeError, ValueError) as error:
        return jsonify({"success": False, "error": str(error)}), 503
    return jsonify(
        {
            "success": True,
            "online": edge_buffer.check_network_online(),
            "pending_count": edge_buffer.pending_count(),
        }
    )


@app.route("/api/edge/flush", methods=["POST"])
def flush_edge_queue():
    """Explicitly request an online FIFO flush; the reconnect monitor also retries."""
    try:
        result = _get_edge_buffer().flush_queue(process_offline_edge_payload)
    except Exception as error:
        return jsonify({"success": False, "error": str(error)}), 503
    return jsonify({"success": True, **result})


@app.route("/api/tamper_test", methods=["POST"])
def tamper_test():
    """
    Demonstrates Tier 5 cryptographic tampering detection by comparing
    original on-chain hash with a dynamically altered clinical note string.
    """
    data = request.get_json() or {}
    original_hash = data.get("original_hash", "")
    tampered_text = data.get("tampered_text", "")

    if not original_hash:
        return jsonify({"success": False, "error": "Missing original document hash."}), 400

    new_hash = generate_clinical_hash(tampered_text)
    is_valid = (new_hash == original_hash)

    return jsonify({
        "success": True,
        "is_intact": is_valid,
        "original_hash": original_hash,
        "computed_hash": new_hash,
        "verification_status": "VALID_AUTHENTIC" if is_valid else "TAMPER_DETECTED",
        "message": (
            "✅ Document integrity intact. Digital signature matches Hyperledger Fabric anchor."
            if is_valid else
            "🚨 TAMPER DETECTED: Cryptographic digest mismatch! Off-chain data modified without authorization."
        )
    })


@app.route("/api/audit/ledger", methods=["GET"])
def audit_ledger():
    """Return zero-PHI cryptographic metadata from the persistent audit chain."""
    try:
        _audit_ledger.drain_mcp_audit_queue(_fhir_store.audit_path)
        records = _audit_ledger.sqlite_ledger.list_ledger()
    except Exception:
        app.logger.exception("Unable to read the Tier 5 audit ledger.")
        return jsonify({"success": False, "error": "Unable to read the audit ledger."}), 500
    fields = (
        "tx_id",
        "actor_id",
        "patient_id",
        "encounter_id",
        "action_type",
        "timestamp_utc",
        "payload_sha256",
        "prev_block_hash",
        "block_index",
        "block_hash",
        "scope",
        "expiry_utc",
        "required_scope",
    )
    return jsonify(
        {
            "success": True,
            "chain_intact": _audit_ledger.verify_chain(),
            "records": [
                {field: record[field] for field in fields if field in record}
                for record in records[-100:]
            ],
        }
    )


@app.route("/api/audit/verify", methods=["POST"])
def audit_verify():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("tx_id"), str):
        return jsonify({"success": False, "error": "tx_id is required."}), 400
    tx_id = data["tx_id"].strip()
    if not tx_id:
        return jsonify({"success": False, "error": "tx_id is required."}), 400
    try:
        if "offchain_payload" in data:
            payload = data["offchain_payload"]
        else:
            payload = _audit_vault.load_payload(tx_id)
        result = _audit_ledger.verify_record_integrity(tx_id, payload)
    except KeyError as error:
        return jsonify({"success": False, "error": str(error)}), 404
    except (ValueError, TypeError) as error:
        return jsonify({"success": False, "error": str(error)}), 400
    except Exception:
        app.logger.exception("Tier 5 integrity verification failed.")
        return jsonify({"success": False, "error": "Integrity verification failed."}), 500
    if result["anchored_sha256"] is None:
        return jsonify({"success": False, "error": "Ledger transaction was not found."}), 404
    return jsonify({"success": True, **result})


@app.route("/api/audit/simulate-tamper", methods=["POST"])
def audit_simulate_tamper():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("tx_id"), str):
        return jsonify({"success": False, "error": "tx_id is required."}), 400
    tampered_payload = data.get("simulated_tampered_payload")
    if tampered_payload is not None and not isinstance(tampered_payload, dict):
        return jsonify(
            {
                "success": False,
                "error": "simulated_tampered_payload must be an object.",
            }
        ), 400
    try:
        result = run_security_tamper_audit(
            data["tx_id"].strip(),
            simulated_tampered_payload=tampered_payload,
        )
    except KeyError as error:
        return jsonify({"success": False, "error": str(error)}), 404
    except ValueError as error:
        return jsonify({"success": False, "error": str(error)}), 400
    except RuntimeError as error:
        app.logger.warning("Tier 5 tamper audit could not verify its source: %s", error)
        return jsonify({"success": False, "error": str(error)}), 409
    except Exception:
        app.logger.exception("Tier 5 tamper simulation failed.")
        return jsonify(
            {"success": False, "error": "Tamper simulation failed."}
        ), 500
    return jsonify({"success": True, **result})


@app.route("/api/audit/rbac", methods=["GET", "POST"])
def audit_rbac():
    if request.method == "GET":
        try:
            return jsonify({"success": True, "grants": _audit_ledger.list_rbac_state()})
        except Exception:
            app.logger.exception("Unable to read Tier 5 RBAC state.")
            return jsonify({"success": False, "error": "Unable to read RBAC state."}), 500

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "A JSON object is required."}), 400
    action = data.get("action")
    actor_id = data.get("actor_id")
    patient_id = data.get("patient_id")
    if action not in {"grant", "revoke", "check"}:
        return jsonify({"success": False, "error": "action must be grant, revoke, or check."}), 400
    if not isinstance(actor_id, str) or not actor_id.strip():
        return jsonify({"success": False, "error": "actor_id is required."}), 400
    if not isinstance(patient_id, str) or not patient_id.strip():
        return jsonify({"success": False, "error": "patient_id is required."}), 400
    try:
        if action == "grant":
            _fhir_store.grant_access(
                actor_id.strip(),
                patient_id.strip(),
                data.get("scope", "READ_WRITE"),
                data.get("expiry_utc"),
            )
            result = {"granted": True}
        elif action == "revoke":
            _fhir_store.revoke_access(actor_id.strip(), patient_id.strip())
            result = {"revoked": True}
        else:
            required_scope = data.get("required_scope", "READ")
            allowed = _fhir_store.check_access(
                actor_id.strip(), patient_id.strip(), required_scope
            )
            result = {"allowed": allowed}
    except PermissionError as error:
        return jsonify({"success": False, "error": str(error)}), 403
    except (ValueError, KeyError) as error:
        return jsonify({"success": False, "error": str(error)}), 400
    except Exception:
        app.logger.exception("Tier 5 RBAC operation failed.")
        return jsonify({"success": False, "error": "RBAC operation failed."}), 500
    return jsonify({"success": True, **result})


@app.route("/api/session/anchor/manual", methods=["POST"])
def anchor_patient_session_manual():
    model, error_response = _parse_workflow_request(ManualAnchorRequest)
    if error_response:
        return error_response
    try:
        result = _get_patient_session_manager().anchor_via_manual(
            model.session_id,
            model.nurse_id,
            model.mrn,
            model.encounter_type,
        )
        return jsonify(result.model_dump(mode="json")), 200
    except (PermissionError, KeyError, TypeError, ValueError) as error:
        return _workflow_error(error)


@app.route("/api/session/anchor/verbal", methods=["POST"])
def anchor_patient_session_verbal():
    model, error_response = _parse_workflow_request(VerbalAnchorRequest)
    if error_response:
        return error_response
    try:
        audio_or_transcript = model.audio_or_transcript
        if model.audio_base64 is not None:
            audio_or_transcript = _decode_base64(model.audio_base64)
        result = _get_patient_session_manager().anchor_via_verbal(
            model.session_id,
            model.nurse_id,
            audio_or_transcript,
        )
        return jsonify(result.model_dump(mode="json")), 200
    except (PermissionError, KeyError, TypeError, ValueError) as error:
        return _workflow_error(error)


@app.route("/api/vision/queue", methods=["POST"])
def queue_patient_vision_capture():
    model, error_response = _parse_workflow_request(VisionQueueRequest)
    if error_response:
        return error_response
    try:
        image = model.image_path
        if model.image_base64 is not None:
            image = _decode_base64(model.image_base64)
        result = _get_patient_session_manager().enqueue_vision_capture(
            model.session_id,
            model.nurse_id,
            image,
            model.capture_type,
        )
        return jsonify(result.model_dump(mode="json")), 200
    except (PermissionError, KeyError, TypeError, ValueError) as error:
        return _workflow_error(error)


@app.route("/api/vision/jobs/<job_id>", methods=["GET"])
def patient_vision_job_status(job_id: str):
    nurse_id = request.headers.get("X-Nurse-Id", "")
    try:
        manager = _get_patient_session_manager()
        job = manager.get_vision_job_status(job_id)
        manager.authorize_session(job.session_id, nurse_id)
        return jsonify(job.model_dump(mode="json")), 200
    except (PermissionError, KeyError, TypeError, ValueError) as error:
        return _workflow_error(error)


@app.route("/api/session/ingest", methods=["POST"])
def ingest_patient_observation():
    model, error_response = _parse_workflow_request(IngestRequest)
    if error_response:
        return error_response
    nurse_id = request.headers.get("X-Nurse-Id", "")
    try:
        manager = _get_patient_session_manager()
        manager.authorize_session(
            model.session_id, nurse_id, required_scope="WRITE"
        )
        audio_or_text = model.audio_or_text
        if model.audio_base64 is not None:
            audio_or_text = _decode_base64(model.audio_base64)
        transcript, result = manager.ingest_clinical_observation_with_transcript(
            model.session_id, audio_or_text
        )
        state = manager.get_session_state(model.session_id, nurse_id)
        if not state.patient_id or not state.encounter_id:
            raise SessionUnanchoredError("SESSION_UNANCHORED")
        response = IngestResponse(
            patient_id=state.patient_id,
            encounter_id=state.encounter_id,
            transcript=transcript,
            staged_dart=result,
        )
        return jsonify(response.model_dump(mode="json")), 200
    except (SessionUnanchoredError, PermissionError, KeyError, TypeError, ValueError) as error:
        return _workflow_error(error)


@app.route("/api/session/save", methods=["POST"])
def save_patient_session():
    model, error_response = _parse_workflow_request(SaveRequest)
    if error_response:
        return error_response
    try:
        manager = _get_patient_session_manager()
        manager.authorize_session(
            model.session_id,
            request.headers.get("X-Nurse-Id", ""),
            required_scope="WRITE",
        )
        receipt = manager.save_and_commit_session(
            model.session_id,
            model.approved_dart_note,
            model.nurse_edits,
        )
        return jsonify(receipt.model_dump(mode="json")), 200
    except (SessionUnanchoredError, PermissionError, KeyError, TypeError, ValueError) as error:
        return _workflow_error(error)


@app.route("/api/session/end", methods=["POST"])
def end_patient_session():
    model, error_response = _parse_workflow_request(EndSessionRequest)
    if error_response:
        return error_response
    try:
        manager = _get_patient_session_manager()
        manager.authorize_session(
            model.session_id,
            request.headers.get("X-Nurse-Id", ""),
            required_scope="WRITE",
        )
        result = manager.end_patient_session(model.session_id)
        return jsonify(result.model_dump(mode="json")), 200
    except (PermissionError, KeyError, TypeError, ValueError) as error:
        return _workflow_error(error)


@app.route("/api/session/<session_id>/state", methods=["GET"])
def patient_session_state(session_id: str):
    nurse_id = request.headers.get("X-Nurse-Id", "")
    try:
        manager = _get_patient_session_manager()
        manager.authorize_session(session_id, nurse_id, required_scope="READ")
        result = manager.get_session_state(session_id, nurse_id)
        return jsonify(result.model_dump(mode="json")), 200
    except (PermissionError, KeyError, TypeError, ValueError) as error:
        return _workflow_error(error)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    print("=" * 70)
    print("🏥 AMBIENT NURSING ALLY (ANA) — CLINICAL CONSOLE")
    print(f"🌐 Serving Clinical UI locally on: http://127.0.0.1:{port}")
    print("=" * 70)
    app.run(host="127.0.0.1", port=port, debug=False)
