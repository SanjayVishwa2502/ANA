"""Focused tests for web UI input-mode validation."""

import base64
import io
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from web_ui.app import app
from tier3_rag.temporal_rag_engine import LocalAnswerModelUnavailableError


class TestWebUI(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.edge_buffer = Mock()
        self.edge_buffer.check_network_online.return_value = True
        self.edge_buffer.pending_count.return_value = 0
        self.edge_buffer.flush_queue.return_value = {
            "status": "EMPTY",
            "flushed_count": 0,
            "pending_count": 0,
        }
        self.edge_buffer_patch = patch(
            "web_ui.app._get_edge_buffer",
            return_value=self.edge_buffer,
        )
        self.edge_buffer_patch.start()
        self.addCleanup(self.edge_buffer_patch.stop)

    def test_text_mode_requires_staff_mrn_and_text(self):
        response = self.client.post(
            "/api/run_pipeline",
            json={"input_mode": "text", "patient_id": "MRN48291"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("Staff name is required", response.get_json()["error"])

    def test_unanchored_text_returns_status_without_running_pipeline_nodes(self):
        response = self.client.post(
            "/api/run_pipeline",
            json={
                "input_mode": "text",
                "transcript": "Hi.",
                "staff_name": "Nurse Example",
            },
        )
        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["pipeline_status"], "IGNORED_OR_UNANCHORED")
        self.assertEqual(
            payload["tier1_perception"]["patient_context_anchor"]["message"],
            "Please select a bed, scan a wristband QR, or state the Bed/MRN first.",
        )
        self.assertEqual(payload["tier2_nlp"]["dart_note"], {})

    def test_context_session_id_must_be_text(self):
        response = self.client.post(
            "/api/run_pipeline",
            json={
                "input_mode": "text",
                "transcript": "Hi.",
                "staff_name": "Nurse Example",
                "context_session_id": 123,
            },
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["error"], "context_session_id must be text.")

    def test_edge_status_reports_server_connectivity_and_queue_depth(self):
        self.edge_buffer.check_network_online.return_value = False
        self.edge_buffer.pending_count.return_value = 3

        response = self.client.get("/api/edge/status")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_json(),
            {"success": True, "online": False, "pending_count": 3},
        )

    @patch("web_ui.app.query_patient_history")
    def test_historical_query_endpoint_returns_ranked_sources_and_latency(self, query):
        query.return_value = {
            "patient_id": "MRN48291",
            "query": "What were the latest vitals?",
            "answer": "BP 165/95, HR 135.",
            "latency_ms": 42.5,
            "sources": [
                {
                    "chunk_id": "vitals",
                    "section": "VITAL SIGNS",
                    "content": "BP 165/95, HR 135.",
                    "timestamp_utc": "2026-12-01T10:00:00Z",
                    "age_hours": 0.1,
                    "decay_weight": 0.994,
                    "final_score": 0.84,
                }
            ],
        }

        response = self.client.post(
            "/api/query_patient_history",
            json={
                "patient_id": "48291",
                "query": " What were the latest vitals? ",
                "top_k": 4,
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["latency_ms"], 42.5)
        self.assertEqual(payload["sources"][0]["final_score"], 0.84)
        query.assert_called_once_with(
            patient_id="MRN48291",
            query="What were the latest vitals?",
            top_k=4,
        )

    def test_historical_query_endpoint_validates_patient_and_top_k(self):
        invalid_patient = self.client.post(
            "/api/query_patient_history",
            json={"patient_id": "Bed 1", "query": "latest vitals"},
        )
        self.assertEqual(invalid_patient.status_code, 400)

        invalid_top_k = self.client.post(
            "/api/query_patient_history",
            json={"patient_id": "MRN48291", "query": "latest vitals", "top_k": True},
        )
        self.assertEqual(invalid_top_k.status_code, 400)

    @patch("web_ui.app.query_patient_history")
    def test_historical_query_returns_actionable_service_unavailable(self, query):
        query.side_effect = LocalAnswerModelUnavailableError(
            "Start Ollama at localhost:11434."
        )

        response = self.client.post(
            "/api/query_patient_history",
            json={"patient_id": "MRN48291", "query": "latest vitals"},
        )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.get_json(),
            {
                "success": False,
                "code": "LOCAL_LLM_UNAVAILABLE",
                "error": "Start Ollama at localhost:11434.",
            },
        )

    def test_reconnect_endpoint_flushes_encrypted_edge_queue(self):
        self.edge_buffer.flush_queue.return_value = {
            "status": "FLUSHED",
            "flushed_count": 2,
            "pending_count": 0,
        }

        response = self.client.post("/api/edge/flush")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_json(),
            {
                "success": True,
                "status": "FLUSHED",
                "flushed_count": 2,
                "pending_count": 0,
            },
        )
        self.edge_buffer.flush_queue.assert_called_once()

    @patch("web_ui.app.approve_hitl_submission")
    def test_approve_endpoint_passes_edited_draft_to_master_gate(self, approve):
        approve.return_value = {
            "shift_session_id": "shift_123",
            "pipeline_status": "SUCCESS",
            "status_summary": "approved",
            "dart_note": {"data": []},
            "confidence_score": 0.9,
            "requires_manual_flag": False,
            "hitl_approved": True,
            "hitl_reviewer": "Nurse Example",
            "hitl_timestamp": "2026-12-01T00:00:00+00:00",
            "clinical_chunks": [],
            "rag_retrieval_results": [],
            "fhir_patient_record": {},
            "medication_safety_report": "",
            "document_hash": "hash",
            "ledger_tx_id": "tx",
            "tamper_check_result": {},
        }
        edited_payload = {"data": [{"text": "edited"}]}

        response = self.client.post(
            "/api/approve_hitl_submission",
            json={"session_id": "shift_123", "edited_payload": edited_payload},
        )

        self.assertEqual(response.status_code, 200)
        approve.assert_called_once_with("shift_123", edited_payload)
        self.assertEqual(response.get_json()["pipeline_status"], "SUCCESS")

    @patch("web_ui.app.reject_hitl_submission")
    def test_reject_endpoint_returns_quarantine_without_downstream_output(self, reject):
        reject.return_value = {
            "shift_session_id": "shift_456",
            "pipeline_status": "ISOLATED_QUARANTINED",
            "status_summary": "quarantined",
            "hitl_reviewer": "Nurse Example",
            "hitl_timestamp": "2026-12-01T00:00:00+00:00",
            "hitl_rejection_reason": "Nurse rejected",
        }

        response = self.client.post(
            "/api/reject_hitl_submission",
            json={"session_id": "shift_456"},
        )

        self.assertEqual(response.status_code, 200)
        reject.assert_called_once_with("shift_456")
        self.assertFalse(response.get_json()["checkpoint_hitl"]["hitl_approved"])

    def test_review_ui_contains_field_level_vitals_editor(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b'id="dartVitalsList"', response.data)
        self.assertIn(b'id="historicalQueryPanel"', response.data)

    def test_dashboard_marks_audio_upload_as_demo_only(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b'id="scribeAudioUpload"', response.data)
        self.assertIn(b'Upload Audio (Demo Only)', response.data)
        self.assertIn(b'id="scribeTranscriptOutput"', response.data)
        self.assertIn(
            b'audio upload is not suitable for real clinical implementation',
            response.data,
        )

    @patch("web_ui.app._get_patient_session_manager")
    def test_ingest_returns_audio_transcript_with_staged_observation(self, get_manager):
        manager = Mock()
        manager.ingest_clinical_observation_with_transcript.return_value = (
            "Patient reports pain 2/10.",
            {"data": [{"text": "Patient reports pain 2/10."}]},
        )
        manager.get_session_state.return_value = SimpleNamespace(
            patient_id="MRN48291",
            encounter_id="ENC-2026-002",
        )
        get_manager.return_value = manager

        response = self.client.post(
            "/api/session/ingest",
            headers={"X-Nurse-Id": "Nurse_Auth_8841"},
            json={
                "session_id": "session-123",
                "audio_base64": base64.b64encode(b"recorded audio").decode("ascii"),
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["transcript"], "Patient reports pain 2/10.")
        self.assertEqual(payload["staged_dart"]["data"][0]["text"], "Patient reports pain 2/10.")
        manager.ingest_clinical_observation_with_transcript.assert_called_once_with(
            "session-123", b"recorded audio"
        )

    def test_approve_endpoint_rejects_malformed_edited_payload(self):
        response = self.client.post(
            "/api/approve_hitl_submission",
            json={"session_id": "shift_123", "edited_payload": {}},
        )

        self.assertEqual(response.status_code, 400)
        self.assertFalse(response.get_json()["success"])

    @patch("web_ui.app.run_ana_master_pipeline", return_value={"pipeline_status": "SUCCESS"})
    def test_processed_audio_upload_is_removed_from_temporary_staging(self, _run_pipeline):
        uploaded = self.client.post(
            "/api/upload_audio",
            data={"audio": (io.BytesIO(b"temporary audio"), "recording.wav")},
            content_type="multipart/form-data",
        )
        self.assertEqual(uploaded.status_code, 200)
        audio_path = uploaded.get_json()["relative_path"]
        upload_name = audio_path.partition("/")[2]
        staged_path = Path(app.config["UPLOAD_FOLDER"]) / upload_name
        self.assertTrue(staged_path.is_file())

        processed = self.client.post(
            "/api/run_pipeline",
            json={
                "input_mode": "audio",
                "audio_path": audio_path,
                "staff_name": "Nurse Example",
            },
        )

        self.assertEqual(processed.status_code, 200)
        self.assertFalse(staged_path.exists())

    @patch("web_ui.app.run_ana_master_pipeline")
    def test_text_mode_passes_manual_input_without_audio(self, run_pipeline):
        run_pipeline.return_value = {
            "shift_session_id": "internal_thread",
            "staff_name": "Nurse Example",
            "input_mode": "text",
            "pipeline_status": "ISOLATED_QUARANTINED",
            "status_summary": "quarantined",
            "raw_transcript": "MRN48291. HI.",
            "cleaned_transcript": "MRN48291. HI.",
            "verbal_corrections": [],
            "speech_timestamps": [],
            "patient_context_anchor": {
                "anchored": False,
                "anchored_mrn": "UNKNOWN",
                "details": "manual test",
            },
            "patient_id": "MRN48291",
            "scrubbed_text": "MRN48291. HI.",
            "entities_detected": [],
            "dart_note": {},
            "confidence_score": 0.2,
            "requires_manual_flag": True,
            "hitl_approved": False,
            "hitl_reviewer": "Nurse_Auth_8841",
            "hitl_timestamp": "",
            "hitl_rejection_reason": "manual test",
            "clinical_chunks": [],
            "rag_retrieval_results": [],
            "fhir_patient_record": None,
            "medication_safety_report": None,
            "document_hash": "",
            "ledger_tx_id": "",
            "tamper_check_result": {},
        }

        response = self.client.post(
            "/api/run_pipeline",
            json={
                "input_mode": "text",
                "patient_id": "48291",
                "transcript": "HI.",
                "staff_name": "Nurse Example",
            },
        )

        self.assertEqual(response.status_code, 200)
        run_pipeline.assert_called_once()
        call = run_pipeline.call_args.kwargs
        self.assertIsNone(call["audio_file_path"])
        self.assertEqual(call["input_mode"], "text")
        self.assertEqual(call["manual_transcript"], "HI.")
        self.assertEqual(call["patient_id"], "MRN48291")
        self.assertEqual(response.get_json()["staff_name"], "Nurse Example")


if __name__ == "__main__":
    unittest.main()
