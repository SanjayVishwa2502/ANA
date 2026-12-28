"""Focused tests for the persistent SQLite Tier 5 ledger."""

import hashlib
import json
import sqlite3
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tier5_security.ledger_engine import CryptographicAuditLedger, OffChainEncryptedVault
from tier5_security.sqlite_ledger import SQLiteAppendOnlyLedger, detect_ledger_backend


def subprocess_result(returncode, stdout=""):
    return subprocess.CompletedProcess(
        args=["docker"], returncode=returncode, stdout=stdout, stderr=""
    )


class TestSQLiteAppendOnlyLedger(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.ledger = SQLiteAppendOnlyLedger(self.root / "ledger_store")

    def test_sqlite_triggers_reject_direct_block_updates_and_deletes(self):
        receipt = self.ledger.logEvent(
            "nurse-test", "patient-test", "DART_NOTE_APPROVED", {"note": "private text"}
        )
        connection = sqlite3.connect(self.ledger.db_path)
        try:
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    "UPDATE ledger_blocks SET action_type='ALTERED' WHERE tx_id=?",
                    (receipt["tx_id"],),
                )
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    "DELETE FROM ledger_blocks WHERE tx_id=?",
                    (receipt["tx_id"],),
                )
        finally:
            connection.close()

    def test_camel_case_and_snake_case_interfaces_commit_and_verify(self):
        grant = self.ledger.grantAccess(
            "nurse-test", "patient-test", "READ_WRITE"
        )
        self.assertEqual(grant["action_type"], "ACCESS_GRANTED")
        self.assertTrue(self.ledger.checkAccess("nurse-test", "patient-test"))

        payload = {"action": ["Administered 0.4 mg sublingual nitroglycerin"]}
        receipt = self.ledger.logEvent(
            "nurse-test", "patient-test", "DART_NOTE_APPROVED", payload
        )
        self.assertTrue(self.ledger.verifyEvent(receipt["tx_id"], payload)["verified"])
        self.assertTrue(self.ledger.check_access("nurse-test", "patient-test"))
        snake_receipt = self.ledger.log_event(
            "nurse-test", "patient-test", "MCP_EVENT", {"event": "synthetic"}
        )
        self.assertTrue(
            self.ledger.verify_event(
                snake_receipt["tx_id"], {"event": "synthetic"}
            )["verified"]
        )

        self.ledger.grant_access("nurse-test", "patient-test", "READ")
        revoked = self.ledger.revoke_access("nurse-test", "patient-test")
        self.assertEqual(revoked["action_type"], "ACCESS_REVOKED")
        self.assertFalse(self.ledger.checkAccess("nurse-test", "patient-test"))
        self.assertTrue(self.ledger.verify_chain())
        self.assertEqual(
            [row["action_type"] for row in self.ledger.list_ledger()],
            [
                "ACCESS_GRANTED",
                "ACCESS_CHECKED",
                "DART_NOTE_APPROVED",
                "ACCESS_CHECKED",
                "MCP_EVENT",
                "ACCESS_GRANTED",
                "ACCESS_REVOKED",
                "ACCESS_CHECKED",
            ],
        )

    def test_dosage_tampering_returns_security_alert_and_database_is_zero_phi(self):
        payload = {
            "action": ["Administered 0.4 mg sublingual nitroglycerin"],
            "data": ["Synthetic nursing audit test"],
        }
        receipt = self.ledger.logEvent(
            "nurse-test", "patient-test", "DART_NOTE_APPROVED", payload
        )
        tampered = {
            "action": ["Administered 4.0 mg sublingual nitroglycerin"],
            "data": ["Synthetic nursing audit test"],
        }

        result = self.ledger.verifyEvent(receipt["tx_id"], tampered)

        self.assertFalse(result["verified"])
        self.assertTrue(result["alert_triggered"])
        self.assertEqual(result["alert_code"], "HASH_MISMATCH_SECURITY_ALERT")
        self.assertNotEqual(result["on_chain_sha256"], result["recomputed_sha256"])
        stored_bytes = self.ledger.db_path.read_bytes()
        for clinical_text in (
            b"Administered 0.4 mg",
            b"Administered 4.0 mg",
            b"Synthetic nursing audit test",
        ):
            self.assertNotIn(clinical_text, stored_bytes)

    def test_router_defaults_to_sqlite_when_docker_is_unavailable(self):
        with patch("tier5_security.sqlite_ledger.shutil.which", return_value=None), patch(
            "tier5_security.sqlite_ledger._system_ram_gb", return_value=8.0
        ):
            result = detect_ledger_backend()
        self.assertEqual(result["backend"], "SQLITE_APPEND_ONLY_LEDGER")
        self.assertFalse(result["docker_fabric_ready"])
        self.assertEqual(result["ram_gb"], 8.0)

    def test_router_selects_fabric_only_at_the_ram_threshold_with_live_peer(self):
        def detect_with_ram(ram_gb):
            docker_results = [
                subprocess_result(0),
                subprocess_result(0, "peer0.org1.example.com\norderer.example.com\n"),
                subprocess_result(0, "peer version"),
            ]
            with patch(
                "tier5_security.sqlite_ledger.shutil.which", return_value="docker"
            ), patch(
                "tier5_security.sqlite_ledger._system_ram_gb",
                return_value=ram_gb,
            ), patch(
                "tier5_security.sqlite_ledger.subprocess.run",
                side_effect=docker_results,
            ):
                return detect_ledger_backend()

        result = detect_with_ram(16.0)
        self.assertEqual(result["backend"], "FABRIC_TEST_NETWORK")
        self.assertTrue(result["docker_fabric_ready"])
        below_threshold = detect_with_ram(15.99)
        self.assertEqual(below_threshold["backend"], "SQLITE_APPEND_ONLY_LEDGER")
        self.assertTrue(below_threshold["docker_fabric_ready"])

    def test_sqlite_access_check_rejects_expired_grant(self):
        expired = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
        self.ledger.grantAccess(
            "nurse-test", "patient-test", "READ", expiry_utc=expired
        )
        self.assertFalse(self.ledger.checkAccess("nurse-test", "patient-test", "READ"))

    def test_verify_event_detects_broken_block_hash_chain(self):
        payload = {"event": "synthetic"}
        receipt = self.ledger.logEvent(
            "nurse-test", "patient-test", "MCP_EVENT", payload
        )
        connection = sqlite3.connect(self.ledger.db_path)
        try:
            connection.execute("DROP TRIGGER prevent_ledger_update")
            connection.execute(
                "UPDATE ledger_blocks SET payload_sha256=? WHERE tx_id=?",
                ("f" * 64, receipt["tx_id"]),
            )
            connection.commit()
        finally:
            connection.close()
        result = self.ledger.verifyEvent(receipt["tx_id"], payload)
        self.assertFalse(result["verified"])
        self.assertFalse(result["chain_intact"])
        self.assertEqual(result["alert_code"], "HASH_MISMATCH_SECURITY_ALERT")

    def test_sqlite_block_hash_covers_encounter_id(self):
        self.ledger.logEvent(
            "nurse-test",
            "patient-test",
            "MCP_EVENT",
            {"event": "synthetic"},
            encounter_id="encounter-original",
        )
        connection = sqlite3.connect(self.ledger.db_path)
        try:
            connection.execute("DROP TRIGGER prevent_ledger_update")
            connection.execute(
                "UPDATE ledger_blocks SET encounter_id=?",
                ("encounter-altered",),
            )
            connection.commit()
        finally:
            connection.close()

        self.assertFalse(self.ledger.verify_chain())

    def test_sqlite_block_hash_covers_optional_metadata(self):
        compatibility_ledger = CryptographicAuditLedger(self.root / "audit")
        compatibility_ledger.grant_access(
            "nurse-test", "patient-test", scope="READ"
        )
        connection = sqlite3.connect(compatibility_ledger.sqlite_ledger.db_path)
        try:
            connection.execute("DROP TRIGGER prevent_ledger_update")
            connection.execute(
                "UPDATE ledger_blocks SET extra_metadata_json=?",
                ('{"scope":"WRITE","expiry_utc":null}',),
            )
            connection.commit()
        finally:
            connection.close()

        self.assertFalse(compatibility_ledger.sqlite_ledger.verify_chain())

    def test_sqlite_upgrades_and_verifies_legacy_hashes(self):
        legacy_root = self.root / "legacy"
        legacy_root.mkdir()
        database_path = legacy_root / "audit_ledger.db"
        tx_id = "tx_legacy"
        actor_id = "nurse-test"
        patient_id = "patient-token"
        action_type = "MCP_EVENT"
        timestamp = "2026-01-01T00:00:00+00:00"
        payload_hash = "a" * 64
        previous_hash = "0" * 64
        material = (
            f"1|{tx_id}|{actor_id}|{patient_id}|{action_type}|"
            f"{timestamp}|{payload_hash}|{previous_hash}"
        )
        block_hash = hashlib.sha256(material.encode("utf-8")).hexdigest()
        connection = sqlite3.connect(database_path)
        try:
            connection.execute(
                "CREATE TABLE ledger_blocks ("
                "block_index INTEGER PRIMARY KEY AUTOINCREMENT, "
                "tx_id TEXT UNIQUE NOT NULL, actor_id TEXT NOT NULL, "
                "patient_id TEXT NOT NULL, encounter_id TEXT, "
                "action_type TEXT NOT NULL, timestamp_utc TEXT NOT NULL, "
                "payload_sha256 TEXT NOT NULL, prev_block_hash TEXT NOT NULL, "
                "block_hash TEXT NOT NULL)"
            )
            connection.execute(
                "INSERT INTO ledger_blocks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    1,
                    tx_id,
                    actor_id,
                    patient_id,
                    "encounter-legacy",
                    action_type,
                    timestamp,
                    payload_hash,
                    previous_hash,
                    block_hash,
                ),
            )
            connection.commit()
        finally:
            connection.close()

        legacy_ledger = SQLiteAppendOnlyLedger(legacy_root)

        self.assertTrue(legacy_ledger.verify_chain())
        self.assertEqual(legacy_ledger.list_ledger()[0]["hash_version"], 1)

    def test_compatibility_jsonl_and_sqlite_mismatch_fails_chain_check(self):
        compatibility_ledger = CryptographicAuditLedger(self.root / "audit")
        payload = {"event": "synthetic"}
        compatibility_ledger.anchor_event(
            "nurse-test", "patient-test", "MCP_EVENT", payload
        )
        records = compatibility_ledger.list_ledger()
        records[0]["action_type"] = "ALTERED_EVENT"
        records[0]["block_hash"] = compatibility_ledger._block_hash(records[0])
        compatibility_ledger.ledger_path.write_text(
            "".join(
                json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                for record in records
            ),
            encoding="utf-8",
        )

        self.assertTrue(compatibility_ledger._chain_intact(records))
        self.assertTrue(compatibility_ledger.sqlite_ledger.verify_chain())
        self.assertFalse(compatibility_ledger.verify_chain())
        result = compatibility_ledger.verify_record_integrity(
            records[0]["tx_id"], payload
        )
        self.assertFalse(result["verified"])
        self.assertFalse(result["chain_intact"])

    def test_jsonl_optional_metadata_is_compared_with_sqlite(self):
        compatibility_ledger = CryptographicAuditLedger(self.root / "audit")
        compatibility_ledger.grant_access(
            "nurse-test", "patient-test", scope="READ"
        )
        records = compatibility_ledger.list_ledger()
        records[0]["scope"] = "WRITE"
        records[0]["block_hash"] = compatibility_ledger._block_hash(records[0])
        compatibility_ledger.ledger_path.write_text(
            "".join(
                json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                for record in records
            ),
            encoding="utf-8",
        )

        self.assertTrue(compatibility_ledger._chain_intact(records))
        self.assertTrue(compatibility_ledger.sqlite_ledger.verify_chain())
        self.assertFalse(compatibility_ledger.verify_chain())

    def test_record_integrity_fails_closed_when_sqlite_copy_is_missing(self):
        compatibility_ledger = CryptographicAuditLedger(self.root / "audit")
        payload = {"event": "synthetic"}
        receipt = compatibility_ledger.anchor_event(
            "nurse-test", "patient-test", "MCP_EVENT", payload
        )
        connection = sqlite3.connect(compatibility_ledger.sqlite_ledger.db_path)
        try:
            connection.execute("DROP TRIGGER prevent_ledger_delete")
            connection.execute("DELETE FROM ledger_blocks")
            connection.commit()
        finally:
            connection.close()

        result = compatibility_ledger.verify_record_integrity(
            receipt["tx_id"], payload
        )

        self.assertFalse(result["verified"])
        self.assertFalse(result["chain_intact"])
        self.assertTrue(result["alert_triggered"])

    def test_pipeline_audit_verifies_authentic_and_flags_tampered_dart(self):
        from main import ana_master_pipeline

        compatibility_ledger = CryptographicAuditLedger(self.root / "audit")
        vault = OffChainEncryptedVault(compatibility_ledger.ledger_dir)
        payload = {"approved_dart_note": {"data": ["Synthetic observation"]}}
        receipt = compatibility_ledger.anchor_event(
            "nurse-test", "patient-test", "DART_NOTE_APPROVED", payload
        )
        vault.store_payload(receipt["tx_id"], payload)

        with patch.object(
            ana_master_pipeline,
            "CryptographicAuditLedger",
            return_value=compatibility_ledger,
        ), patch.object(
            ana_master_pipeline, "OffChainEncryptedVault", return_value=vault
        ):
            result = ana_master_pipeline.run_security_tamper_audit(receipt["tx_id"])

        self.assertTrue(result["authentic_verification"]["verified"])
        self.assertFalse(result["verified"])
        self.assertTrue(result["alert_triggered"])
        self.assertEqual(result["alert_code"], "HASH_MISMATCH_SECURITY_ALERT")
        self.assertEqual(vault.load_payload(receipt["tx_id"]), payload)

    def test_pipeline_audit_accepts_unchanged_payload_without_alert(self):
        from main import ana_master_pipeline

        compatibility_ledger = CryptographicAuditLedger(self.root / "audit")
        vault = OffChainEncryptedVault(compatibility_ledger.ledger_dir)
        payload = {"approved_dart_note": {"data": ["Synthetic observation"]}}
        receipt = compatibility_ledger.anchor_event(
            "nurse-test", "patient-test", "HITL_DART_SAVED", payload
        )
        vault.store_payload(receipt["tx_id"], payload)

        with patch.object(
            ana_master_pipeline,
            "CryptographicAuditLedger",
            return_value=compatibility_ledger,
        ), patch.object(
            ana_master_pipeline, "OffChainEncryptedVault", return_value=vault
        ):
            result = ana_master_pipeline.run_security_tamper_audit(
                receipt["tx_id"],
                simulated_tampered_payload=payload,
            )

        self.assertTrue(result["authentic_verification"]["verified"])
        self.assertTrue(result["verified"])
        self.assertFalse(result["alert_triggered"])
        self.assertIsNone(result["alert_code"])

    def test_pipeline_audit_rejects_hash_only_access_events(self):
        from main import ana_master_pipeline

        compatibility_ledger = CryptographicAuditLedger(self.root / "audit")
        vault = OffChainEncryptedVault(compatibility_ledger.ledger_dir)
        receipt = compatibility_ledger.anchor_event(
            "nurse-test",
            "patient-test",
            "ACCESS_CHECKED",
            {"required_scope": "READ", "allowed": True},
        )

        with patch.object(
            ana_master_pipeline,
            "CryptographicAuditLedger",
            return_value=compatibility_ledger,
        ), patch.object(
            ana_master_pipeline, "OffChainEncryptedVault", return_value=vault
        ):
            with self.assertRaisesRegex(ValueError, "hash-only ACCESS_CHECKED event"):
                ana_master_pipeline.run_security_tamper_audit(receipt["tx_id"])

    def test_pipeline_audit_reads_saved_record_written_directly_to_sqlite(self):
        from main import ana_master_pipeline

        compatibility_ledger = CryptographicAuditLedger(self.root / "audit")
        vault = OffChainEncryptedVault(compatibility_ledger.ledger_dir)
        payload = {"approved_dart_note": {"data": ["Synthetic saved note"]}}
        tx_id = "tx_sqlite_only"
        compatibility_ledger.sqlite_ledger.logEvent(
            "nurse-test",
            "patient-test",
            "HITL_DART_SAVED",
            payload,
            tx_id=tx_id,
        )
        vault.store_payload(tx_id, payload)

        with patch.object(
            ana_master_pipeline,
            "CryptographicAuditLedger",
            return_value=compatibility_ledger,
        ), patch.object(
            ana_master_pipeline, "OffChainEncryptedVault", return_value=vault
        ):
            result = ana_master_pipeline.run_security_tamper_audit(
                tx_id,
                simulated_tampered_payload=payload,
            )
            tampered_result = ana_master_pipeline.run_security_tamper_audit(tx_id)

        self.assertTrue(result["authentic_verification"]["verified"])
        self.assertTrue(result["verified"])
        self.assertFalse(result["alert_triggered"])
        self.assertTrue(tampered_result["authentic_verification"]["verified"])
        self.assertFalse(tampered_result["verified"])
        self.assertTrue(tampered_result["alert_triggered"])
        self.assertEqual(vault.load_payload(tx_id), payload)

    def test_audit_api_lists_and_verifies_sqlite_only_saved_record(self):
        from web_ui import app as web_app

        store = SimpleNamespace(audit_path=self.root / "empty_audit.jsonl")
        compatibility_ledger = CryptographicAuditLedger(self.root / "audit")
        vault = OffChainEncryptedVault(compatibility_ledger.ledger_dir)
        payload = {"approved_dart_note": {"data": ["Synthetic saved note"]}}
        tx_id = "tx_sqlite_only_api"
        compatibility_ledger.sqlite_ledger.logEvent(
            "nurse-test",
            "patient-test",
            "HITL_DART_SAVED",
            payload,
            tx_id=tx_id,
        )
        vault.store_payload(tx_id, payload)

        patches = (
            patch.object(web_app, "_audit_ledger", compatibility_ledger),
            patch.object(web_app, "_audit_vault", vault),
            patch.object(web_app, "_fhir_store", store),
            patch.object(compatibility_ledger, "drain_mcp_audit_queue"),
        )
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

        client = web_app.app.test_client()
        ledger_response = client.get("/api/audit/ledger")
        verify_response = client.post(
            "/api/audit/verify",
            json={"tx_id": tx_id},
        )

        record = next(
            item
            for item in ledger_response.get_json()["records"]
            if item["tx_id"] == tx_id
        )
        self.assertEqual(record["action_type"], "HITL_DART_SAVED")
        self.assertTrue(verify_response.get_json()["verified"])

    def test_tamper_audit_api_and_ui_expose_hashes_without_payload_text(self):
        from web_ui import app as web_app

        audit_result = {
            "tx_id": "tx-demo",
            "authentic_verification": {"verified": True},
            "tampered_verification": {"verified": False},
            "verified": False,
            "alert_triggered": True,
            "alert_code": "HASH_MISMATCH_SECURITY_ALERT",
            "on_chain_sha256": "a" * 64,
            "recomputed_sha256": "b" * 64,
            "chain_intact": True,
        }
        with patch.object(
            web_app, "run_security_tamper_audit", return_value=audit_result
        ) as audit:
            client = web_app.app.test_client()
            response = client.post(
                "/api/audit/simulate-tamper", json={"tx_id": "tx-demo"}
            )
            page = client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_json()["alert_code"], "HASH_MISMATCH_SECURITY_ALERT"
        )
        self.assertIn(b'id="verifyIntegrityBtn"', page.data)
        self.assertIn(b'id="simulateTamperBtn"', page.data)
        self.assertIn(b'id="auditTargetHash"', page.data)
        self.assertIn(b"SIMULATE TAMPER", page.data)
        self.assertIn(b"hash-only audit events do not have payloads to test", page.data)
        audit.assert_called_once_with("tx-demo", simulated_tampered_payload=None)


if __name__ == "__main__":
    unittest.main()
