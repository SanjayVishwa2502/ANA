import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from tier2_nlp.dart_flowsheet_engine import DARTFlowsheetEngine
from tier4_orchestration.langgraph_agent import NursingShiftAgent
from tier4_orchestration.mcp_tool_server import ClinicalMCPToolServer
from tier4_orchestration.mock_fhir_server import (
    DEFAULT_NURSE_ID,
    MockSmartOnFHIRStore,
)
from tier1_perception.offline_edge_buffer import OfflineEdgeBuffer
from tier3_rag.temporal_rag_engine import TemporalHybridRAGEngine
from tier5_security.ledger_engine import OffChainEncryptedVault
from tier5_security.sqlite_ledger import SQLiteAppendOnlyLedger, patient_token
from main.patient_session_manager import (
    PatientSessionOrchestrator,
    SessionUnanchoredError,
)
from web_ui.app import app


class _MemoryRAGIndex:
    def __init__(self):
        self.chunks = []

    def add_chunks(self, chunks):
        self.chunks.extend(dict(chunk) for chunk in chunks)
        return len(chunks)


class _PassThroughRedactor:
    @staticmethod
    def redact_text(text):
        return {"redacted_text": text, "entities_masked": []}


class _TokenAwareIndex:
    def __init__(self, patient_id):
        self.chunks_metadata = [{"patient_id": patient_id}]
        self.calls = []
        self.chunk = {
            "chunk_id": "saved-note",
            "patient_id": patient_id,
            "section": "DATA",
            "content": "Patient reports pain.",
            "timestamp_utc": "2026-12-02T00:00:00Z",
        }

    def search_dual_branch(self, query, patient_id, top_k):
        self.calls.append(patient_id)
        if patient_id != self.chunk["patient_id"]:
            return {"dense_results": [], "sparse_results": []}
        hit = {
            "chunk_id": self.chunk["chunk_id"],
            "chunk": self.chunk,
            "rank": 1,
        }
        return {"dense_results": [hit], "sparse_results": [hit]}


class TestBackendPatientWorkflow(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = MockSmartOnFHIRStore(self.root / "fhir")
        self.store.seed_default_data(limit=0)
        self.rag = _MemoryRAGIndex()
        self.vault = OffChainEncryptedVault(self.root / "vault")
        self.mcp = ClinicalMCPToolServer(self.store)
        self.shift_agent = NursingShiftAgent(tool_server=self.mcp)
        self.manager = PatientSessionOrchestrator(
            fhir_store=self.store,
            ledger=self.store.ledger.sqlite_ledger,
            vault=self.vault,
            rag_index=self.rag,
            dart_engine=DARTFlowsheetEngine(use_ollama=False),
            redactor=_PassThroughRedactor(),
            mcp_tool_server=self.mcp,
            shift_agent=self.shift_agent,
            vision_processor=lambda _: {},
        )
        self.addCleanup(self.manager.shutdown)
        self.client = app.test_client()
        self.manager_patch = patch(
            "web_ui.app._get_patient_session_manager",
            return_value=self.manager,
        )
        self.manager_patch.start()
        self.addCleanup(self.manager_patch.stop)

    def _anchor(self, session_id="manual-session"):
        return self.manager.anchor_via_manual(
            session_id, DEFAULT_NURSE_ID, "MRN48291"
        )

    def test_unanchored_ingest_is_locked_and_vague_verbal_input_prompts(self):
        response = self.client.post(
            "/api/session/anchor/verbal",
            json={
                "session_id": "unanchored",
                "nurse_id": DEFAULT_NURSE_ID,
                "audio_or_transcript": "Hi.",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["status"], "UNANCHORED_PROMPT")
        self.assertEqual(
            response.get_json()["message"],
            "I'm listening. Please scan wristband, speak the patient MRN, or enter it manually before charting.",
        )

        locked = self.client.post(
            "/api/session/ingest",
            headers={"X-Nurse-Id": DEFAULT_NURSE_ID},
            json={"session_id": "unanchored", "audio_or_text": "BP 120/80."},
        )
        self.assertEqual(locked.status_code, 423)
        self.assertEqual(locked.get_json()["code"], "SESSION_UNANCHORED")

        invalid = self.client.post(
            "/api/session/anchor/manual",
            json={"session_id": "invalid", "nurse_id": DEFAULT_NURSE_ID},
        )
        self.assertEqual(invalid.status_code, 422)

    def test_manual_verbal_and_async_vision_anchors(self):
        manual = self._anchor()
        self.assertEqual(manual.session.state, "ANCHORED")
        self.assertEqual(manual.session.patient_id, "MRN48291")

        verbal = self.manager.anchor_via_verbal(
            "verbal-session",
            DEFAULT_NURSE_ID,
            "MRN48291. Patient Jonathan Harker reports pain 5/10.",
        )
        self.assertEqual(verbal.status, "ANCHORED")
        self.assertTrue(verbal.staged_dart)

        started = threading.Event()
        release = threading.Event()

        def delayed_vision(_image):
            started.set()
            release.wait(timeout=2)
            return {
                "patient_id": "MRN48291",
                "ehr_flowsheet": {"heart_rate_bpm": 78},
            }

        self.manager.vision_processor = delayed_vision
        queued = self.manager.enqueue_vision_capture(
            "vision-session", DEFAULT_NURSE_ID, b"synthetic-image", "WRISTBAND"
        )
        self.assertEqual(queued.status, "QUEUED")
        self.assertTrue(started.wait(timeout=1))
        self.assertIn(
            self.manager.get_vision_job_status(queued.job_id).status,
            {"PROCESSING", "COMPLETED"},
        )
        release.set()
        deadline = time.monotonic() + 2
        status = self.manager.get_vision_job_status(queued.job_id)
        while status.status not in {"COMPLETED", "FAILED"} and time.monotonic() < deadline:
            time.sleep(0.01)
            status = self.manager.get_vision_job_status(queued.job_id)
        self.assertEqual(status.status, "COMPLETED")
        self.assertEqual(status.patient_id, "MRN48291")
        self.assertEqual(status.staged_vision_vitals["heart_rate_bpm"]["value"], 78)
        self.assertEqual(
            self.manager.get_session_state("vision-session").state, "ANCHORED"
        )
        draft = self.manager.ingest_clinical_observation(
            "vision-session", "Patient reports pain 2/10."
        )
        self.assertEqual(
            draft["flowsheet_vitals"]["heart_rate_bpm"]["value"], 78
        )
        receipt = self.manager.save_and_commit_session("vision-session", draft)
        self.assertEqual(
            self.vault.load_payload(receipt.tx_id)["approved_dart_note"]
            ["flowsheet_vitals"]["heart_rate_bpm"]["value"],
            78,
        )

    def test_staging_has_no_rag_fhir_or_ledger_side_effects(self):
        patient_path = self.store._patient_path("MRN48291")
        fhir_before = patient_path.read_bytes()
        blocks_before = len(self.store.ledger.sqlite_ledger.list_ledger())

        self._anchor("staged")
        draft = self.manager.ingest_clinical_observation(
            "staged",
            "Patient Jonathan Harker reports pain 5/10. BP 120/80. "
            "Administered 5 mg medication.",
        )

        self.assertTrue(draft["requires_manual_flag"])
        self.assertEqual(self.rag.chunks, [])
        self.assertEqual(patient_path.read_bytes(), fhir_before)
        self.assertEqual(
            len(self.store.ledger.sqlite_ledger.list_ledger()), blocks_before
        )

    def test_save_commits_vault_rag_fhir_shift_memory_and_zero_phi_ledger(self):
        self._anchor("save-session")
        draft = self.manager.ingest_clinical_observation(
            "save-session",
            "Patient Jonathan Harker reports pain 5/10. BP 120/80. "
            "Administered 5 mg medication.",
        )
        receipt = self.manager.save_and_commit_session(
            "save-session", draft, nurse_edits={"teaching": []}
        )

        self.assertEqual(receipt.patient_id, "MRN48291")
        self.assertEqual(receipt.encounter_id, "ENC-2026-002")
        self.assertTrue(receipt.fhir_resource_ids)
        self.assertGreater(receipt.rag_chunks_indexed, 0)
        self.assertEqual(
            receipt.sha256_hash,
            self.store.ledger.compute_canonical_sha256(
                self.vault.load_payload(receipt.tx_id)
            ),
        )
        encrypted = self.vault.payload_dir.joinpath(f"{receipt.tx_id}.enc")
        self.assertTrue(encrypted.is_file())
        self.assertNotIn("Jonathan Harker", encrypted.read_text(encoding="ascii"))

        self.assertTrue(self.rag.chunks)
        for chunk in self.rag.chunks:
            self.assertEqual(chunk["patient_id"], patient_token("MRN48291"))
            self.assertEqual(chunk["metadata"]["encounter_id"], receipt.encounter_id)
            self.assertNotIn("MRN48291", chunk["content"])
            self.assertNotIn("Jonathan Harker", chunk["content"])

        patient = self.store.get_patient("MRN48291")
        self.assertTrue(
            any(
                item.get("encounter", {}).get("reference")
                == f"Encounter/{receipt.encounter_id}"
                for item in patient["document_references"]
            )
        )
        memory = self.shift_agent.checkpointer.get(
            {"configurable": {"thread_id": f"{DEFAULT_NURSE_ID}:MRN48291"}}
        )
        self.assertIsNotNone(memory)
        self.assertEqual(
            self.store.ledger.sqlite_ledger.list_ledger()[-1]["action_type"],
            "HITL_DART_SAVED",
        )

        stored_bytes = self.store.ledger.sqlite_ledger.db_path.read_bytes()
        self.assertNotIn(b"MRN48291", stored_bytes)
        self.assertNotIn(b"Jonathan Harker", stored_bytes)
        ledger_journal = self.store.ledger.ledger_path.read_bytes()
        self.assertNotIn(b"MRN48291", ledger_journal)
        self.assertNotIn(b"Jonathan Harker", ledger_journal)

    def test_end_relocks_session_and_prevents_later_writes(self):
        self._anchor("end-session")
        session = self.manager.end_patient_session("end-session")
        self.assertEqual(session.state, "UNANCHORED")
        self.assertIsNone(session.patient_id)
        with self.assertRaises(SessionUnanchoredError):
            self.manager.ingest_clinical_observation(
                "end-session", "BP 120/80."
            )

    def test_save_flushes_only_this_sessions_encrypted_offline_chunks(self):
        edge = OfflineEdgeBuffer(
            self.root / "edge",
            key=b"e" * 32,
            key_path=self.root / "edge.key",
            health_url="http://127.0.0.1:1/health",
        )
        self.manager.offline_edge_buffer = edge
        self._anchor("offline-session")
        queued = self.manager.enqueue_offline_observation(
            "offline-session", "Patient reports pain 3/10."
        )
        other = edge.enqueue_payload(
            b"other-session-data",
            patient_id="MRN48292",
            modality="TEXT",
            anchor_method="VOICE_TRIGGER",
            metadata={"session_id": "another-session"},
        )
        draft = self.manager.get_session_state("offline-session").staged_dart

        self.manager.save_and_commit_session("offline-session", draft)

        self.assertIn(
            queued["queue_id"],
            [row["id"] for row in edge.get_queue_rows()],
        )
        rows = {row["id"]: row for row in edge.get_queue_rows()}
        self.assertEqual(rows[queued["queue_id"]]["status"], "COMMITTED")
        self.assertEqual(rows[other["queue_id"]]["status"], "PENDING")

    def test_temporal_rag_resolves_mrn_to_pseudonymous_index_key(self):
        token = patient_token("MRN48291")
        index = _TokenAwareIndex(token)
        engine = TemporalHybridRAGEngine(
            dual_branch_index=index,
            cross_encoder_fn=lambda pairs: [1.0] * len(pairs),
        )

        result = engine.retrieve_ranked_context(
            "pain", patient_id="MRN48291", top_k=1
        )

        self.assertEqual(index.calls, [token])
        self.assertEqual(result["patient_id"], "MRN48291")
        self.assertEqual(result["results"][0]["chunk_id"], "saved-note")

    def test_flask_workflow_routes_preserve_json_contracts(self):
        manual = self.client.post(
            "/api/session/anchor/manual",
            json={
                "session_id": "route-session",
                "nurse_id": DEFAULT_NURSE_ID,
                "mrn": "MRN48291",
            },
        )
        self.assertEqual(manual.status_code, 200)
        self.assertEqual(manual.get_json()["session"]["state"], "ANCHORED")
        headers = {"X-Nurse-Id": DEFAULT_NURSE_ID}

        state = self.client.get(
            "/api/session/route-session/state", headers=headers
        )
        self.assertEqual(state.status_code, 200)
        self.assertEqual(state.get_json()["patient_id"], "MRN48291")

        ingest = self.client.post(
            "/api/session/ingest",
            headers=headers,
            json={
                "session_id": "route-session",
                "audio_or_text": "Patient reports pain 2/10. BP 120/80.",
            },
        )
        self.assertEqual(ingest.status_code, 200)
        self.assertEqual(ingest.get_json()["status"], "STAGED")

        saved = self.client.post(
            "/api/session/save",
            headers=headers,
            json={
                "session_id": "route-session",
                "approved_dart_note": ingest.get_json()["staged_dart"],
            },
        )
        self.assertEqual(saved.status_code, 200)
        self.assertIn("sha256_hash", saved.get_json())

        ended = self.client.post(
            "/api/session/end",
            headers=headers,
            json={"session_id": "route-session"},
        )
        self.assertEqual(ended.status_code, 200)
        self.assertEqual(ended.get_json()["state"], "UNANCHORED")

    def test_sqlite_patient_tokens_and_non_auditing_access_checks(self):
        ledger = SQLiteAppendOnlyLedger(self.root / "isolated-ledger")
        ledger.grantAccess("Nurse_Test", "MRN99123", "WRITE")
        initial = len(ledger.list_ledger())
        self.assertTrue(
            ledger.checkAccess(
                "Nurse_Test", "MRN99123", "WRITE", log_audit=False
            )
        )
        self.assertEqual(len(ledger.list_ledger()), initial)
        raw = ledger.db_path.read_bytes()
        self.assertNotIn(b"MRN99123", raw)
        self.assertIn(patient_token("MRN99123").encode("ascii"), raw)


if __name__ == "__main__":
    unittest.main()
