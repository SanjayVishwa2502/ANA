"""AES-256-GCM encrypted FIFO buffer for offline clinical capture payloads."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Generator, Mapping, Optional, Sequence

import requests
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

PipelineCallback = Callable[[bytes, Dict[str, Any]], Any]

_LOGGER = logging.getLogger(__name__)
_DEFAULT_HEALTH_URL = "http://127.0.0.1:5001/health"
_ALLOWED_MODALITIES = {"AUDIO", "VISUAL_CHART", "TEXT"}
_ALLOWED_ANCHOR_METHODS = {
    "ROSTER_TAP",
    "QR_SCAN",
    "VOICE_TRIGGER",
    "CAMERA_QR_SCAN",
}
_NONCE_LENGTH = 12
_WIPE_CHUNK_SIZE = 64 * 1024


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _load_or_create_key(key_path: Path) -> bytes:
    environment_key = os.environ.get("ANA_EDGE_KEY")
    if environment_key:
        try:
            key = bytes.fromhex(environment_key)
        except ValueError as error:
            raise ValueError("ANA_EDGE_KEY must be a 64-character hexadecimal AES-256 key.") from error
        if len(key) != 32:
            raise ValueError("ANA_EDGE_KEY must decode to exactly 32 bytes.")
        return key

    key_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(
            str(key_path),
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            0o600,
        )
    except FileExistsError:
        try:
            key = bytes.fromhex(key_path.read_text(encoding="ascii").strip())
        except (OSError, UnicodeError, ValueError) as error:
            raise RuntimeError(f"Unable to read the AES key file at {key_path}.") from error
        if len(key) != 32:
            raise RuntimeError(f"The AES key file at {key_path} must contain 32 bytes.")
        return key

    key = AESGCM.generate_key(bit_length=256)
    try:
        with os.fdopen(descriptor, "w", encoding="ascii") as key_file:
            key_file.write(key.hex())
            key_file.flush()
            os.fsync(key_file.fileno())
    except OSError:
        try:
            key_path.unlink(missing_ok=True)
        except OSError:
            _LOGGER.exception("Unable to clean up incomplete edge key file %s.", key_path)
        raise
    return key


def _normalize_timestamp(value: Optional[str]) -> str:
    if value is None:
        captured_at = datetime.now(timezone.utc)
    else:
        try:
            captured_at = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError("capture_timestamp_utc must be an ISO-8601 timestamp.") from error
        if captured_at.tzinfo is None:
            raise ValueError("capture_timestamp_utc must include a timezone.")
        captured_at = captured_at.astimezone(timezone.utc)
    return captured_at.isoformat(timespec="microseconds").replace("+00:00", "Z")


def _extract_tx_id(result: Any) -> Optional[str]:
    if isinstance(result, str):
        return result.strip() or None
    if isinstance(result, Mapping):
        for key in ("tx_id", "ledger_tx_id"):
            value = result.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


class OfflineEdgeBuffer:
    """Encrypt captured bytes and flush them in capture-time FIFO order."""

    def __init__(
        self,
        cache_dir: Optional[os.PathLike[str] | str] = None,
        *,
        key: Optional[bytes] = None,
        key_path: Optional[os.PathLike[str] | str] = None,
        health_url: str = _DEFAULT_HEALTH_URL,
        request_timeout: float = 1.0,
    ) -> None:
        project_root = _project_root()
        self.cache_dir = Path(cache_dir) if cache_dir is not None else project_root / "offline_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.database_path = self.cache_dir / "edge_queue.db"
        self.key_path = Path(key_path) if key_path is not None else project_root / ".edge_secret.key"
        self.health_url = health_url
        self.request_timeout = request_timeout
        if request_timeout <= 0:
            raise ValueError("request_timeout must be positive.")
        if key is not None and (not isinstance(key, bytes) or len(key) != 32):
            raise ValueError("Offline edge buffer key must be exactly 32 bytes (AES-256).")
        self._cipher = AESGCM(key if key is not None else _load_or_create_key(self.key_path))
        self._lock = threading.RLock()
        self._flush_lock = threading.Lock()
        self._monitor_stop = threading.Event()
        self._monitor_thread: Optional[threading.Thread] = None
        self._initialize_database()
        self._purge_committed_files()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA synchronous=NORMAL")
        return connection

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize_database(self) -> None:
        with self._lock, self._connection() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS queued_payloads (
                    id TEXT PRIMARY KEY,
                    patient_id TEXT NOT NULL,
                    modality TEXT NOT NULL CHECK (modality IN ('AUDIO', 'VISUAL_CHART', 'TEXT')),
                    anchor_method TEXT NOT NULL CHECK (
                        anchor_method IN ('ROSTER_TAP', 'QR_SCAN', 'VOICE_TRIGGER', 'CAMERA_QR_SCAN')
                    ),
                    capture_timestamp_utc TEXT NOT NULL,
                    enc_file_path TEXT NOT NULL UNIQUE,
                    nonce_hex TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('PENDING', 'PROCESSING', 'COMMITTED'))
                )
                """
            )
            connection.execute(
                "UPDATE queued_payloads SET status = 'PENDING' WHERE status = 'PROCESSING'"
            )

    @staticmethod
    def _associated_data(
        queue_id: str,
        patient_id: str,
        modality: str,
        anchor_method: str,
    ) -> bytes:
        return "\0".join((queue_id, patient_id, modality, anchor_method)).encode("utf-8")

    def _validate_metadata(
        self,
        patient_id: str,
        modality: str,
        anchor_method: str,
        metadata: Optional[Mapping[str, Any]],
    ) -> tuple[str, str, str, str]:
        if not isinstance(patient_id, str) or not patient_id.strip():
            raise ValueError("patient_id must be bound at capture time.")
        patient_id = patient_id.strip()
        if modality not in _ALLOWED_MODALITIES:
            raise ValueError("modality must be AUDIO, VISUAL_CHART, or TEXT.")
        if anchor_method not in _ALLOWED_ANCHOR_METHODS:
            raise ValueError(
                "anchor_method must be ROSTER_TAP, QR_SCAN, VOICE_TRIGGER, or CAMERA_QR_SCAN."
            )
        try:
            metadata_json = json.dumps(
                dict(metadata or {}),
                separators=(",", ":"),
                ensure_ascii=False,
            )
        except (TypeError, ValueError) as error:
            raise ValueError("metadata must be JSON serializable.") from error
        return patient_id, modality, anchor_method, metadata_json

    def check_network_online(self, override_status: Optional[bool] = None) -> bool:
        """Return the simulated status when supplied, otherwise probe Mock FHIR health."""
        if override_status is not None:
            if not isinstance(override_status, bool):
                raise TypeError("override_status must be a boolean or None.")
            return override_status
        try:
            response = requests.get(self.health_url, timeout=self.request_timeout)
        except requests.RequestException:
            return False
        return response.status_code == 200

    def enqueue_payload(
        self,
        payload: bytes,
        *,
        patient_id: str,
        modality: str,
        anchor_method: str,
        metadata: Optional[Mapping[str, Any]] = None,
        capture_timestamp_utc: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Encrypt and durably enqueue raw payload bytes without model/GPU imports."""
        if not isinstance(payload, bytes):
            raise TypeError("Offline payload must be raw bytes.")
        patient_id, modality, anchor_method, metadata_json = self._validate_metadata(
            patient_id,
            modality,
            anchor_method,
            metadata,
        )
        queue_id = str(uuid.uuid4())
        timestamp = _normalize_timestamp(capture_timestamp_utc)
        nonce = os.urandom(_NONCE_LENGTH)
        ciphertext = self._cipher.encrypt(
            nonce,
            payload,
            self._associated_data(queue_id, patient_id, modality, anchor_method),
        )
        destination = self.cache_dir / f"{queue_id}.enc"
        temporary = self.cache_dir / f".{queue_id}.tmp"
        try:
            with temporary.open("xb") as encrypted_file:
                encrypted_file.write(ciphertext)
                encrypted_file.flush()
            os.replace(temporary, destination)
            with self._lock, self._connection() as connection:
                connection.execute(
                    """
                    INSERT INTO queued_payloads (
                        id, patient_id, modality, anchor_method, capture_timestamp_utc,
                        enc_file_path, nonce_hex, metadata_json, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING')
                    """,
                    (
                        queue_id,
                        patient_id,
                        modality,
                        anchor_method,
                        timestamp,
                        str(destination),
                        nonce.hex(),
                        metadata_json,
                    ),
                )
        except Exception:
            for path in (temporary, destination):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    _LOGGER.exception("Unable to remove incomplete queue file %s.", path)
            raise
        return {
            "status": "QUEUED_OFFLINE",
            "queue_id": queue_id,
            "patient_id": patient_id,
        }

    def capture_payload(
        self,
        payload: bytes,
        *,
        patient_id: str,
        modality: str,
        anchor_method: str,
        pipeline_callback: Optional[PipelineCallback],
        metadata: Optional[Mapping[str, Any]] = None,
        capture_timestamp_utc: Optional[str] = None,
        override_status: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Queue offline captures or flush older items before processing online data."""
        patient_id, modality, anchor_method, metadata_json = self._validate_metadata(
            patient_id,
            modality,
            anchor_method,
            metadata,
        )
        timestamp = _normalize_timestamp(capture_timestamp_utc)
        if not self.check_network_online(override_status):
            return self.enqueue_payload(
                payload,
                patient_id=patient_id,
                modality=modality,
                anchor_method=anchor_method,
                metadata=json.loads(metadata_json),
                capture_timestamp_utc=timestamp,
            )
        if pipeline_callback is None:
            raise ValueError("pipeline_callback is required when the network is online.")
        flushed = self.flush_queue(pipeline_callback, override_status=True)
        event_metadata = {
            "id": str(uuid.uuid4()),
            "patient_id": patient_id,
            "modality": modality,
            "anchor_method": anchor_method,
            "capture_timestamp_utc": timestamp,
            "metadata": json.loads(metadata_json),
        }
        tx_id = _extract_tx_id(pipeline_callback(payload, event_metadata))
        if tx_id is None:
            raise RuntimeError("Online pipeline did not return a committed ledger tx_id.")
        return {
            "status": "COMMITTED",
            "tx_id": tx_id,
            "patient_id": patient_id,
            "flushed_count": flushed["flushed_count"],
        }

    def _next_pending(
        self, queue_ids: Optional[Sequence[str]] = None
    ) -> Optional[Dict[str, Any]]:
        with self._lock, self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if queue_ids is None:
                row = connection.execute(
                    """
                    SELECT * FROM queued_payloads
                    WHERE status = 'PENDING'
                    ORDER BY capture_timestamp_utc ASC, id ASC
                    LIMIT 1
                    """
                ).fetchone()
            elif queue_ids:
                placeholders = ",".join("?" for _ in queue_ids)
                row = connection.execute(
                    f"""
                    SELECT * FROM queued_payloads
                    WHERE status = 'PENDING' AND id IN ({placeholders})
                    ORDER BY capture_timestamp_utc ASC, id ASC
                    LIMIT 1
                    """,
                    tuple(queue_ids),
                ).fetchone()
            else:
                row = None
            if row is None:
                connection.commit()
                return None
            connection.execute(
                "UPDATE queued_payloads SET status = 'PROCESSING' WHERE id = ?",
                (row["id"],),
            )
            connection.commit()
            return dict(row)

    def _set_pending(self, queue_id: str) -> None:
        with self._lock, self._connection() as connection:
            connection.execute(
                "UPDATE queued_payloads SET status = 'PENDING' WHERE id = ?",
                (queue_id,),
            )

    def _mark_committed(self, row: Mapping[str, Any], tx_id: str) -> None:
        metadata = json.loads(row["metadata_json"])
        metadata["commit_tx_id"] = tx_id
        with self._lock, self._connection() as connection:
            connection.execute(
                """
                UPDATE queued_payloads
                SET status = 'COMMITTED', metadata_json = ?
                WHERE id = ?
                """,
                (
                    json.dumps(metadata, separators=(",", ":"), ensure_ascii=False),
                    row["id"],
                ),
            )

    @staticmethod
    def _secure_delete(path: Path) -> None:
        if not path.exists():
            return
        with path.open("r+b", buffering=0) as encrypted_file:
            remaining = os.fstat(encrypted_file.fileno()).st_size
            zeroes = b"\0" * min(_WIPE_CHUNK_SIZE, max(1, remaining))
            while remaining:
                amount = min(len(zeroes), remaining)
                encrypted_file.write(zeroes[:amount])
                remaining -= amount
            encrypted_file.flush()
            os.fsync(encrypted_file.fileno())
        os.remove(path)

    def _purge_committed_files(self) -> None:
        with self._lock, self._connection() as connection:
            rows = connection.execute(
                "SELECT enc_file_path FROM queued_payloads WHERE status = 'COMMITTED'"
            ).fetchall()
        for row in rows:
            try:
                self._secure_delete(Path(row["enc_file_path"]))
            except OSError:
                _LOGGER.exception(
                    "Unable to purge committed encrypted edge payload %s.",
                    row["enc_file_path"],
                )

    def flush_queue(
        self,
        pipeline_callback: PipelineCallback,
        *,
        override_status: Optional[bool] = None,
        queue_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Commit pending records in UTC FIFO order, retaining every failed item."""
        if not callable(pipeline_callback):
            raise TypeError("pipeline_callback must be callable.")
        if not self.check_network_online(override_status):
            return {
                "status": "OFFLINE",
                "flushed_count": 0,
                "pending_count": self.pending_count(),
            }

        flushed_count = 0
        with self._flush_lock:
            while True:
                row = self._next_pending(queue_ids)
                if row is None:
                    break
                queue_id = row["id"]
                try:
                    nonce = bytes.fromhex(row["nonce_hex"])
                    if len(nonce) != _NONCE_LENGTH:
                        raise ValueError("Stored GCM nonce must be exactly 12 bytes.")
                    ciphertext = Path(row["enc_file_path"]).read_bytes()
                    plaintext = self._cipher.decrypt(
                        nonce,
                        ciphertext,
                        self._associated_data(
                            queue_id,
                            row["patient_id"],
                            row["modality"],
                            row["anchor_method"],
                        ),
                    )
                    metadata = {
                        "id": queue_id,
                        "patient_id": row["patient_id"],
                        "modality": row["modality"],
                        "anchor_method": row["anchor_method"],
                        "capture_timestamp_utc": row["capture_timestamp_utc"],
                        "enc_file_path": row["enc_file_path"],
                        "nonce_hex": row["nonce_hex"],
                        "metadata": json.loads(row["metadata_json"]),
                    }
                    tx_id = _extract_tx_id(pipeline_callback(plaintext, metadata))
                    if tx_id is None:
                        raise RuntimeError(
                            f"Pipeline did not return a committed ledger tx_id for {queue_id}."
                        )
                except Exception:
                    self._set_pending(queue_id)
                    raise

                self._mark_committed(row, tx_id)
                try:
                    self._secure_delete(Path(row["enc_file_path"]))
                except OSError as error:
                    raise RuntimeError(
                        f"Payload {queue_id} committed as {tx_id}, but its encrypted file "
                        "could not be removed."
                    ) from error
                flushed_count += 1

        return {
            "status": "FLUSHED" if flushed_count else "EMPTY",
            "flushed_count": flushed_count,
            "pending_count": self.pending_count(),
        }

    def pending_count(self) -> int:
        with self._lock, self._connection() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS count FROM queued_payloads WHERE status IN ('PENDING', 'PROCESSING')"
            ).fetchone()
        return int(row["count"])

    def get_queue_rows(self) -> list[Dict[str, Any]]:
        """Return queue metadata for status views and deterministic tests."""
        with self._lock, self._connection() as connection:
            rows = connection.execute(
                """
                SELECT id, patient_id, modality, anchor_method, capture_timestamp_utc,
                       enc_file_path, nonce_hex, metadata_json, status
                FROM queued_payloads
                ORDER BY capture_timestamp_utc ASC, id ASC
                """
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["metadata"] = json.loads(item.pop("metadata_json"))
            result.append(item)
        return result

    def start_auto_flush(
        self,
        pipeline_callback: PipelineCallback,
        *,
        poll_interval_seconds: float = 5.0,
    ) -> None:
        """Start a reconnect monitor that automatically retries pending FIFO items."""
        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be positive.")
        if not callable(pipeline_callback):
            raise TypeError("pipeline_callback must be callable.")
        with self._lock:
            if self._monitor_thread and self._monitor_thread.is_alive():
                return
            self._monitor_stop.clear()

            def monitor() -> None:
                while not self._monitor_stop.wait(poll_interval_seconds):
                    if self.pending_count() == 0 or not self.check_network_online():
                        continue
                    try:
                        self.flush_queue(pipeline_callback, override_status=True)
                    except Exception:
                        _LOGGER.exception("Automatic offline edge queue flush failed.")

            self._monitor_thread = threading.Thread(
                target=monitor,
                name="ana-edge-reconnect-monitor",
                daemon=True,
            )
            self._monitor_thread.start()

    def stop_auto_flush(self, *, timeout: Optional[float] = 5.0) -> None:
        self._monitor_stop.set()
        thread = self._monitor_thread
        if thread and thread.is_alive():
            thread.join(timeout=timeout)


_DEFAULT_BUFFER: Optional[OfflineEdgeBuffer] = None
_DEFAULT_BUFFER_LOCK = threading.Lock()


def get_default_offline_edge_buffer() -> OfflineEdgeBuffer:
    """Return the lazily created project-local edge buffer."""
    global _DEFAULT_BUFFER
    with _DEFAULT_BUFFER_LOCK:
        if _DEFAULT_BUFFER is None:
            _DEFAULT_BUFFER = OfflineEdgeBuffer()
        return _DEFAULT_BUFFER


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as temporary_directory:
        cache_dir = Path(temporary_directory) / "offline_cache"
        buffer = OfflineEdgeBuffer(
            cache_dir,
            key=AESGCM.generate_key(bit_length=256),
            health_url="http://127.0.0.1:5001/health",
        )
        active_patient_id = "MRN48291"
        audio_bytes = b"RIFF segmented audio for MRN48291"
        first = buffer.capture_payload(
            audio_bytes,
            patient_id=active_patient_id,
            modality="AUDIO",
            anchor_method="ROSTER_TAP",
            metadata={"staff_name": "Nurse Demo", "sample_rate_hz": 16000},
            capture_timestamp_utc="2026-12-01T10:00:00Z",
            pipeline_callback=None,
            override_status=False,
        )
        image_bytes = b"\x89PNG\r\n\x1a\nmonitor for MRN48292"
        second = buffer.capture_payload(
            image_bytes,
            patient_id="MRN48292",
            modality="VISUAL_CHART",
            anchor_method="CAMERA_QR_SCAN",
            metadata={"chart_type": "VITAL_MONITOR"},
            capture_timestamp_utc="2026-12-01T10:00:01Z",
            pipeline_callback=None,
            override_status=False,
        )
        for queued in (first, second):
            row = next(item for item in buffer.get_queue_rows() if item["id"] == queued["queue_id"])
            ciphertext = Path(row["enc_file_path"]).read_bytes()
            expected_raw = audio_bytes if queued == first else image_bytes
            assert ciphertext and expected_raw not in ciphertext
            assert Path(row["enc_file_path"]).is_file()
        print("Step 1: queued ciphertext for Bed 1 audio and Bed 2 chart.")

        active_patient_id = "MRN48293"
        print(f"Step 2: active UI context moved to {active_patient_id}.")
        delivered = []

        def demo_pipeline(payload: bytes, metadata: Dict[str, Any]) -> str:
            delivered.append((payload, metadata["patient_id"], metadata["modality"]))
            return f"tx_demo_{len(delivered)}"

        result = buffer.flush_queue(demo_pipeline, override_status=True)
        assert result["flushed_count"] == 2
        assert [patient_id for _, patient_id, _ in delivered] == ["MRN48291", "MRN48292"]
        assert [modality for _, _, modality in delivered] == ["AUDIO", "VISUAL_CHART"]
        assert not list(cache_dir.glob("*.enc"))
        assert all(row["status"] == "COMMITTED" for row in buffer.get_queue_rows())
        print("Step 3: FIFO flush preserved capture-time patients and removed encrypted files.")
