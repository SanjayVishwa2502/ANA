import hashlib
import json
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from tier4_orchestration.mcp_tool_server import ClinicalMCPToolServer
from tier4_orchestration.mock_fhir_server import MockSmartOnFHIRStore
from tier5_security.ledger_engine import (
    CryptographicAuditLedger,
    OffChainEncryptedVault,
)


class _EmptyRAG:
    @staticmethod
    def retrieve_ranked_context(query, patient_id, top_k=4):
        return {"query": query, "patient_id": patient_id, "results": []}


class TestTier5CryptographicAudit(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.ledger = CryptographicAuditLedger(self.root / "ledger_store")

    def test_mcp_gate_logs_grant_revoke_and_denies_unauthorized_access(self):
        store = MockSmartOnFHIRStore(self.root)
        store.seed_default_data(limit=0)
        server = ClinicalMCPToolServer(store, rag_engine=_EmptyRAG())
        arguments = {
            "patient_id": "MRN48291",
            "query": "patient history",
            "top_k": 2,
        }

        with self.assertRaises(PermissionError):
            server.call_tool("lookup_patient_history", arguments, "Nurse_Tier5")

        granted = store.grant_access("Nurse_Tier5", "MRN48291", "READ")
        self.assertEqual(granted["scope"], "READ")
        result = server.call_tool("lookup_patient_history", arguments, "Nurse_Tier5")
        self.assertEqual(result["patient_id"], "MRN48291")
        self.assertIn("ACCESS_GRANTED", [item["action_type"] for item in self.ledger.list_ledger()])

        store.revoke_access("Nurse_Tier5", "MRN48291")
        with self.assertRaises(PermissionError):
            server.call_tool("lookup_patient_history", arguments, "Nurse_Tier5")

        action_types = [item["action_type"] for item in self.ledger.list_ledger()]
        self.assertIn("ACCESS_REVOKED", action_types)
        self.assertIn("ACCESS_CHECKED", action_types)
        self.assertIn("PATIENT_HISTORY_ACCESSED", action_types)
        self.assertIn("ACCESS_DENIED", action_types)

    def test_expired_rbac_grant_fails_closed(self):
        expired = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
        self.ledger.grant_access("Nurse_Tier5", "MRN48291", "READ", expired)

        self.assertFalse(self.ledger.check_access("Nurse_Tier5", "MRN48291", "READ"))

    def test_hash_chain_contains_only_metadata_and_vault_encrypts_payload(self):
        payload = {
            "data": [{"text": "Private nursing note with BP 120/80"}],
            "action": [{"text": "Administered ExampleDrug"}],
            "flowsheet_vitals": {"bp_systolic_mmhg": {"value": 120}},
        }
        receipt = self.ledger.anchor_event(
            "Nurse_Tier5", "MRN48291", "DART_NOTE_APPROVED", payload
        )
        vault = OffChainEncryptedVault(self.ledger.ledger_dir)
        encrypted_path = Path(vault.store_payload(receipt["tx_id"], payload))

        self.assertEqual(
            receipt["payload_sha256"],
            self.ledger.compute_canonical_sha256(payload),
        )
        self.assertEqual(vault.load_payload(receipt["tx_id"]), payload)
        self.assertEqual(len((self.ledger.ledger_dir / "vault.key").read_bytes()), 32)
        self.assertNotIn("Private nursing note", encrypted_path.read_text(encoding="ascii"))
        serialized_ledger = self.ledger.ledger_path.read_text(encoding="utf-8")
        for sensitive_value in (
            "Private nursing note",
            "BP 120/80",
            "Administered ExampleDrug",
            '"value":120',
        ):
            self.assertNotIn(sensitive_value, serialized_ledger)
        unicode_payload = {"note": "café"}
        canonical = json.dumps(
            unicode_payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        self.assertEqual(
            self.ledger.compute_canonical_sha256(unicode_payload),
            hashlib.sha256(canonical).hexdigest(),
        )

    def test_hitl_approval_anchors_and_encrypts_approved_dart(self):
        from main import ana_master_pipeline as pipeline

        store = MockSmartOnFHIRStore(self.root)
        store.seed_default_data(limit=0)
        store.grant_access("Nurse_Tier5", "MRN48291", "READ_WRITE")
        payload = {
            "data": [{"text": "Private nursing finding", "confidence": 0.9, "status": "GREEN"}],
            "action": [],
            "response": [],
            "teaching": [],
            "flowsheet_vitals": {},
            "overall_confidence": 0.9,
            "overall_badge": "GREEN",
            "uncertain_fields": [],
            "requires_manual_flag": False,
        }
        state = {
            "shift_session_id": "tier5-approval",
            "staff_name": "Nurse Example",
            "nurse_id": "Nurse_Tier5",
            "patient_id": "MRN48291",
            "encounter_id": "ENC-2026-002",
        }
        with pipeline._PENDING_HITL_SUBMISSIONS_LOCK:
            pipeline._PENDING_HITL_SUBMISSIONS["tier5-approval"] = state
        self.addCleanup(
            lambda: pipeline._PENDING_HITL_SUBMISSIONS.pop("tier5-approval", None)
        )

        with patch.object(pipeline, "get_default_fhir_store", return_value=store), patch.object(
            pipeline, "CryptographicAuditLedger", return_value=self.ledger
        ), patch.object(pipeline, "node_tier3_hybrid_rag", return_value={}), patch.object(
            pipeline, "node_tier4_agentic_mcp", return_value={}
        ), patch.object(pipeline, "node_tier5_blockchain_ledger", return_value={}):
            approved = pipeline.approve_hitl_submission("tier5-approval", payload)

        vault = OffChainEncryptedVault(self.ledger.ledger_dir)
        self.assertEqual(vault.load_payload(approved["ledger_tx_id"]), approved["dart_note"])
        self.assertEqual(
            approved["document_hash"],
            self.ledger.compute_canonical_sha256(approved["dart_note"]),
        )
        attachment = approved["fhir_flowsheet_write"]["document_reference"]["content"][0][
            "attachment"
        ]
        self.assertEqual(
            vault.decrypt_payload(attachment["data"]), approved["dart_note"]
        )
        self.assertNotIn(
            "Private nursing finding",
            self.ledger.ledger_path.read_text(encoding="utf-8"),
        )

    def test_verification_emits_tamper_alert_for_payload_and_changed_block(self):
        receipt = self.ledger.anchor_event(
            "Nurse_Tier5",
            "MRN48291",
            "DART_NOTE_APPROVED",
            {"note": "Original clinical text"},
        )
        altered = {"note": "Original clinical texu"}
        mismatch = self.ledger.verify_record_integrity(receipt["tx_id"], altered)
        self.assertFalse(mismatch["verified"])
        self.assertTrue(mismatch["alert_triggered"])
        self.assertTrue(mismatch["chain_intact"])
        self.assertEqual(
            self.ledger.list_ledger()[-1]["action_type"], "TAMPER_ALERT"
        )

        second = self.ledger.anchor_event(
            "Nurse_Tier5", "MRN48291", "MCP_EVENT", {"event": "safe"}
        )
        records = self.ledger.list_ledger()
        original_digest = records[0]["payload_sha256"]
        records[0]["payload_sha256"] = (
            ("0" if original_digest[0] != "0" else "1") + original_digest[1:]
        )
        self.ledger.ledger_path.write_text(
            "".join(
                json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                for record in records
            ),
            encoding="utf-8",
        )

        changed_chain = self.ledger.verify_record_integrity(
            second["tx_id"], {"event": "safe"}
        )
        self.assertFalse(changed_chain["verified"])
        self.assertTrue(changed_chain["alert_triggered"])
        self.assertFalse(changed_chain["chain_intact"])
        alert = json.loads(
            (self.ledger.ledger_dir / "tamper_alerts.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[-1]
        )
        self.assertEqual(alert["action_type"], "TAMPER_ALERT")

    def test_benchmark_reports_throughput_latency_and_detection(self):
        result = self.ledger.benchmark_ledger_throughput(num_transactions=5)

        self.assertGreater(result["tps"], 0)
        self.assertGreaterEqual(result["mean_latency_ms"], 0)
        self.assertGreaterEqual(result["p95_latency_ms"], 0)
        self.assertEqual(result["tamper_detection_accuracy"], 1.0)

    def test_audit_queue_drain_is_idempotent_and_fabric_cli_can_be_selected(self):
        queue = self.root / "audit_queue.jsonl"
        event = {
            "event_id": "event-001",
            "actor_id": "Nurse_Tier5",
            "patient_id": "MRN48291",
            "encounter_id": "ENC001",
            "event_type": "PATIENT_HISTORY_ACCESSED",
            "payload_sha256": "a" * 64,
        }
        queue.write_text(json.dumps(event) + "\n", encoding="utf-8")

        first = self.ledger.drain_mcp_audit_queue(queue)
        second = self.ledger.drain_mcp_audit_queue(queue)
        self.assertEqual(len(first), 1)
        self.assertEqual(second, [])
        self.assertEqual(
            first[0]["payload_sha256"],
            self.ledger.compute_canonical_sha256(event),
        )

        fabric_ledger = CryptographicAuditLedger(
            self.root / "fabric_ledger",
            fabric_peer_command=["fake-peer"],
        )
        completed = subprocess.CompletedProcess(
            args=["fake-peer"], returncode=0, stdout="", stderr=""
        )
        with patch("tier5_security.ledger_engine.shutil.which", return_value="C:\\fake-peer.exe"), patch(
            "tier5_security.ledger_engine.subprocess.run",
            return_value=completed,
        ) as run:
            receipt = fabric_ledger.anchor_event(
                "Nurse_Tier5",
                "MRN48291",
                "MCP_EVENT",
                {"event_id": "fabric-event"},
            )

        self.assertEqual(receipt["backend_mode"], "fabric_cli")
        self.assertIn("chaincode", run.call_args.args[0])

    def test_audit_api_lists_metadata_verifies_payload_and_manages_rbac(self):
        from web_ui import app as web_app

        store = MockSmartOnFHIRStore(self.root)
        store.seed_default_data(limit=0)
        vault = OffChainEncryptedVault(self.ledger.ledger_dir)
        payload = {"note": "Encrypted audit API test"}
        receipt = self.ledger.anchor_event(
            "Nurse_Tier5", "MRN48291", "DART_NOTE_APPROVED", payload
        )
        vault.store_payload(receipt["tx_id"], payload)
        patches = (
            patch.object(web_app, "_audit_ledger", self.ledger),
            patch.object(web_app, "_audit_vault", vault),
            patch.object(web_app, "_fhir_store", store),
        )
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

        client = web_app.app.test_client()
        page = client.get("/")
        ledger_response = client.get("/api/audit/ledger")
        verify_response = client.post(
            "/api/audit/verify", json={"tx_id": receipt["tx_id"]}
        )
        grant_response = client.post(
            "/api/audit/rbac",
            json={
                "action": "grant",
                "actor_id": "Nurse_UI",
                "patient_id": "MRN48291",
                "scope": "READ",
            },
        )
        check_response = client.post(
            "/api/audit/rbac",
            json={
                "action": "check",
                "actor_id": "Nurse_UI",
                "patient_id": "MRN48291",
                "required_scope": "READ",
            },
        )
        revoke_response = client.post(
            "/api/audit/rbac",
            json={
                "action": "revoke",
                "actor_id": "Nurse_UI",
                "patient_id": "MRN48291",
            },
        )

        self.assertIn(b'id="tier5AuditPanel"', page.data)
        self.assertTrue(ledger_response.get_json()["chain_intact"])
        self.assertNotIn(
            "Encrypted audit API test",
            json.dumps(ledger_response.get_json()),
        )
        self.assertTrue(verify_response.get_json()["verified"])
        self.assertEqual(grant_response.status_code, 200)
        self.assertTrue(check_response.get_json()["allowed"])
        self.assertEqual(revoke_response.status_code, 200)


if __name__ == "__main__":
    unittest.main()
