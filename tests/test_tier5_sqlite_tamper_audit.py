"""Focused tests for the persistent SQLite Tier 5 ledger."""

import sqlite3
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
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

    def test_pipeline_audit_verifies_authentic_and_flags_tampered_dart(self):
        from main import ana_master_pipeline

        compatibility_ledger = CryptographicAuditLedger(self.root / "audit")
        vault = OffChainEncryptedVault(compatibility_ledger.ledger_dir)
        payload = {"action": ["Administered 0.4 mg sublingual nitroglycerin"]}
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
        self.assertIn(b'id="auditTamperButton"', page.data)
        self.assertIn(b'id="auditTamperAnchoredHash"', page.data)
        self.assertIn(b'id="auditTamperRecomputedHash"', page.data)
        audit.assert_called_once_with("tx-demo", simulated_tampered_payload=None)


if __name__ == "__main__":
    unittest.main()
