"""Tests for encrypted capture-time patient binding and FIFO edge delivery."""

import os
import threading
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from tier1_perception.offline_edge_buffer import OfflineEdgeBuffer


class TestOfflineEdgeBuffer(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.cache_dir = Path(self.temporary_directory.name) / "offline_cache"
        self.buffer = OfflineEdgeBuffer(
            self.cache_dir,
            key=AESGCM.generate_key(bit_length=256),
            health_url="http://127.0.0.1:5001/health",
        )

    def queue(self, payload, patient_id, modality, timestamp):
        return self.buffer.capture_payload(
            payload,
            patient_id=patient_id,
            modality=modality,
            anchor_method="ROSTER_TAP",
            metadata={"capture": "test"},
            capture_timestamp_utc=timestamp,
            pipeline_callback=None,
            override_status=False,
        )

    def test_ciphertext_uses_unique_nonces_and_fifo_uses_capture_time(self):
        later = b"audio bytes for Bed 1"
        earlier = b"chart bytes for Bed 2"
        self.queue(later, "MRN48291", "AUDIO", "2026-12-01T10:00:02Z")
        self.queue(earlier, "MRN48292", "VISUAL_CHART", "2026-12-01T10:00:01Z")

        rows = self.buffer.get_queue_rows()
        self.assertEqual([row["patient_id"] for row in rows], ["MRN48292", "MRN48291"])
        self.assertNotEqual(rows[0]["nonce_hex"], rows[1]["nonce_hex"])
        self.assertTrue(all(len(bytes.fromhex(row["nonce_hex"])) == 12 for row in rows))
        for row, plaintext in zip(rows, (earlier, later)):
            encrypted_path = Path(row["enc_file_path"])
            ciphertext = encrypted_path.read_bytes()
            self.assertTrue(encrypted_path.is_file())
            self.assertNotIn(plaintext, ciphertext)
            self.assertEqual(
                self.buffer._cipher.decrypt(
                    bytes.fromhex(row["nonce_hex"]),
                    ciphertext,
                    self.buffer._associated_data(
                        row["id"],
                        row["patient_id"],
                        row["modality"],
                        row["anchor_method"],
                    ),
                ),
                plaintext,
            )

        delivered = []

        def callback(payload, metadata):
            delivered.append((payload, metadata["patient_id"]))
            return {"tx_id": f"tx_{len(delivered)}"}

        result = self.buffer.flush_queue(callback, override_status=True)
        self.assertEqual(result["flushed_count"], 2)
        self.assertEqual(
            delivered,
            [(earlier, "MRN48292"), (later, "MRN48291")],
        )
        self.assertFalse(list(self.cache_dir.glob("*.enc")))
        self.assertEqual(
            [row["status"] for row in self.buffer.get_queue_rows()],
            ["COMMITTED", "COMMITTED"],
        )

    def test_failed_commit_keeps_ciphertext_and_returns_row_to_pending(self):
        payload = b"clinical audio"
        queued = self.queue(payload, "MRN48291", "AUDIO", "2026-12-01T10:00:00Z")
        row = self.buffer.get_queue_rows()[0]
        encrypted_path = Path(row["enc_file_path"])

        with self.assertRaisesRegex(RuntimeError, "did not return a committed ledger tx_id"):
            self.buffer.flush_queue(lambda *_: None, override_status=True)

        self.assertTrue(encrypted_path.is_file())
        self.assertEqual(self.buffer.get_queue_rows()[0]["status"], "PENDING")
        self.assertEqual(self.buffer.pending_count(), 1)

        result = self.buffer.flush_queue(
            lambda *_: {"ledger_tx_id": "tx_recovered"},
            override_status=True,
        )
        self.assertEqual(result["flushed_count"], 1)
        self.assertFalse(encrypted_path.exists())
        self.assertEqual(queued["patient_id"], "MRN48291")

    def test_online_capture_flushes_older_queue_before_live_payload(self):
        self.queue(b"queued first", "MRN48291", "AUDIO", "2026-12-01T10:00:00Z")
        delivered = []

        def callback(payload, metadata):
            delivered.append((payload, metadata["patient_id"]))
            return f"tx_{len(delivered)}"

        result = self.buffer.capture_payload(
            b"live second",
            patient_id="MRN48292",
            modality="TEXT",
            anchor_method="ROSTER_TAP",
            metadata={},
            capture_timestamp_utc="2026-12-01T10:00:01Z",
            pipeline_callback=callback,
            override_status=True,
        )

        self.assertEqual(
            delivered,
            [(b"queued first", "MRN48291"), (b"live second", "MRN48292")],
        )
        self.assertEqual(result["flushed_count"], 1)
        self.assertEqual(self.buffer.pending_count(), 0)

    def test_network_override_is_deterministic_and_skips_health_request(self):
        with patch("tier1_perception.offline_edge_buffer.requests.get") as get:
            self.assertFalse(self.buffer.check_network_online(override_status=False))
            self.assertTrue(self.buffer.check_network_online(override_status=True))
            get.assert_not_called()

    def test_environment_key_is_used_without_writing_a_local_key_file(self):
        key_path = self.cache_dir.parent / ".edge_secret.key"
        environment_key = AESGCM.generate_key(bit_length=256)
        with patch.dict(os.environ, {"ANA_EDGE_KEY": environment_key.hex()}):
            buffer = OfflineEdgeBuffer(
                self.cache_dir / "environment-key",
                key_path=key_path,
            )

        self.assertFalse(key_path.exists())
        queued = buffer.enqueue_payload(
            b"encrypted with environment key",
            patient_id="MRN48291",
            modality="TEXT",
            anchor_method="ROSTER_TAP",
        )
        self.assertEqual(queued["status"], "QUEUED_OFFLINE")

    def test_reconnect_monitor_flushes_pending_payloads(self):
        self.queue(b"queued payload", "MRN48291", "AUDIO", "2026-12-01T10:00:00Z")
        committed = threading.Event()

        def callback(_payload, _metadata):
            committed.set()
            return "tx_auto_flush"

        with patch.object(self.buffer, "check_network_online", return_value=True):
            self.buffer.start_auto_flush(callback, poll_interval_seconds=0.01)
            try:
                self.assertTrue(committed.wait(2))
            finally:
                self.buffer.stop_auto_flush()

        self.assertEqual(self.buffer.pending_count(), 0)

    def test_generated_key_is_persisted_and_reused_for_fifo_decryption(self):
        cache_dir = self.cache_dir / "generated-key"
        key_path = self.cache_dir.parent / ".edge_secret.key"
        first_buffer = OfflineEdgeBuffer(cache_dir, key_path=key_path)
        queued = first_buffer.enqueue_payload(
            b"payload protected by generated key",
            patient_id="MRN48291",
            modality="TEXT",
            anchor_method="ROSTER_TAP",
        )
        self.assertEqual(len(bytes.fromhex(key_path.read_text(encoding="ascii"))), 32)

        reloaded_buffer = OfflineEdgeBuffer(cache_dir, key_path=key_path)
        delivered = []
        result = reloaded_buffer.flush_queue(
            lambda payload, metadata: delivered.append((payload, metadata["patient_id"]))
            or "tx_reloaded_key",
            override_status=True,
        )

        self.assertEqual(result["flushed_count"], 1)
        self.assertEqual(delivered, [(b"payload protected by generated key", "MRN48291")])
        self.assertEqual(queued["patient_id"], "MRN48291")


if __name__ == "__main__":
    unittest.main()
