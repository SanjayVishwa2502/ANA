"""SQLite-backed append-only SHA-256 ledger for zero-PHI audit metadata."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shlex
import shutil
import sqlite3
import socket
import subprocess
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Mapping, Optional

_ZERO_HASH = "0" * 64
_VALID_SCOPES = {"READ", "WRITE", "READ_WRITE"}
_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock_for(path: Path) -> threading.RLock:
    key = str(path.resolve())
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.RLock())


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def patient_token(patient_id: str) -> str:
    """Return a stable one-way token for a patient identifier."""
    if not isinstance(patient_id, str) or not patient_id:
        raise ValueError("patient_id must be a non-empty string.")
    return hashlib.sha256(patient_id.encode("utf-8")).hexdigest()[:16]


def _expiry_timestamp(value: Optional[str]) -> Optional[datetime]:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expiry_utc must be an ISO-8601 timestamp or None.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("expiry_utc must be an ISO-8601 timestamp.") from error
    if parsed.tzinfo is None:
        raise ValueError("expiry_utc must include a timezone.")
    return parsed.astimezone(timezone.utc)


class SQLiteAppendOnlyLedger:
    """Stores pseudonymous identifiers, timestamps, action metadata, and hashes."""

    def __init__(self, ledger_dir: Optional[os.PathLike[str] | str] = None):
        project_root = Path(__file__).resolve().parents[1]
        self.ledger_dir = Path(ledger_dir) if ledger_dir else project_root / "ledger_store"
        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.ledger_dir / "audit_ledger.db"
        self.database_path = self.db_path
        self._lock = _lock_for(self.db_path)
        self._temporary_permissions: dict[tuple[str, str], str] = {}
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS ledger_blocks (
                    block_index INTEGER PRIMARY KEY AUTOINCREMENT,
                    tx_id TEXT UNIQUE NOT NULL,
                    actor_id TEXT NOT NULL,
                    patient_id TEXT NOT NULL,
                    encounter_id TEXT,
                    action_type TEXT NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    prev_block_hash TEXT NOT NULL,
                    block_hash TEXT NOT NULL,
                    hash_version INTEGER NOT NULL DEFAULT 1,
                    extra_metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS rbac_permissions (
                    actor_id TEXT NOT NULL,
                    patient_id TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    expiry_utc TEXT,
                    active INTEGER NOT NULL DEFAULT 1,
                    updated_tx_id TEXT NOT NULL,
                    PRIMARY KEY (actor_id, patient_id)
                );
                CREATE TRIGGER IF NOT EXISTS prevent_ledger_update
                BEFORE UPDATE ON ledger_blocks
                BEGIN
                    SELECT RAISE(ABORT, 'IMMUTABLE_LEDGER: UPDATE forbidden');
                END;
                CREATE TRIGGER IF NOT EXISTS prevent_ledger_delete
                BEFORE DELETE ON ledger_blocks
                BEGIN
                    SELECT RAISE(ABORT, 'IMMUTABLE_LEDGER: DELETE forbidden');
                END;
                """
            )
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(ledger_blocks)")
            }
            if "hash_version" not in columns:
                connection.execute(
                    "ALTER TABLE ledger_blocks ADD COLUMN "
                    "hash_version INTEGER NOT NULL DEFAULT 1"
                )
            if "extra_metadata_json" not in columns:
                connection.execute(
                    "ALTER TABLE ledger_blocks ADD COLUMN "
                    "extra_metadata_json TEXT NOT NULL DEFAULT '{}'"
                )

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(str(self.db_path), timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def compute_canonical_sha256(payload: Any) -> str:
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    @staticmethod
    def _hash_block(
        block_index: int,
        tx_id: str,
        actor_id: str,
        patient_id: str,
        action_type: str,
        timestamp_utc: str,
        payload_sha256: str,
        prev_block_hash: str,
        encounter_id: Optional[str] = None,
        hash_version: int = 1,
        extra_metadata_json: str = "{}",
    ) -> str:
        if hash_version == 1:
            material = (
                f"{block_index}|{tx_id}|{actor_id}|{patient_id}|{action_type}|"
                f"{timestamp_utc}|{payload_sha256}|{prev_block_hash}"
            )
        elif hash_version == 2:
            material = json.dumps(
                {
                    "block_index": block_index,
                    "tx_id": tx_id,
                    "actor_id": actor_id,
                    "patient_id": patient_id,
                    "encounter_id": encounter_id or "",
                    "action_type": action_type,
                    "timestamp_utc": timestamp_utc,
                    "payload_sha256": payload_sha256,
                    "prev_block_hash": prev_block_hash,
                    "hash_version": hash_version,
                },
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
        elif hash_version == 3:
            material = json.dumps(
                {
                    "block_index": block_index,
                    "tx_id": tx_id,
                    "actor_id": actor_id,
                    "patient_id": patient_id,
                    "encounter_id": encounter_id or "",
                    "action_type": action_type,
                    "timestamp_utc": timestamp_utc,
                    "payload_sha256": payload_sha256,
                    "prev_block_hash": prev_block_hash,
                    "hash_version": hash_version,
                    "extra_metadata_json": extra_metadata_json,
                },
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
        else:
            raise ValueError(f"Unsupported ledger hash version: {hash_version}")
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    @staticmethod
    def _validate_id(value: str, field: str, allow_empty: bool = False) -> str:
        allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
        if not isinstance(value, str) or (not value and not allow_empty):
            raise ValueError(f"{field} must be a non-empty string.")
        if len(value) > 128 or any(character not in allowed for character in value):
            if value:
                raise ValueError(f"{field} contains unsupported characters.")
        return value

    def _chain_intact(self, connection: sqlite3.Connection) -> bool:
        previous_hash = _ZERO_HASH
        expected_index = 1
        rows = connection.execute(
            "SELECT block_index, tx_id, actor_id, patient_id, encounter_id, "
            "action_type, timestamp_utc, payload_sha256, prev_block_hash, block_hash, "
            "hash_version, extra_metadata_json "
            "FROM ledger_blocks ORDER BY block_index"
        )
        for row in rows:
            block_index = int(row["block_index"])
            hash_version = row["hash_version"]
            if hash_version == 3:
                try:
                    metadata = json.loads(row["extra_metadata_json"])
                except (TypeError, json.JSONDecodeError):
                    return False
                if not isinstance(metadata, dict):
                    return False
            if (
                block_index != expected_index
                or row["prev_block_hash"] != previous_hash
                or hash_version not in {1, 2, 3}
                or row["block_hash"]
                != self._hash_block(
                    block_index,
                    row["tx_id"],
                    row["actor_id"],
                    row["patient_id"],
                    row["action_type"],
                    row["timestamp_utc"],
                    row["payload_sha256"],
                    row["prev_block_hash"],
                    row["encounter_id"],
                    hash_version,
                    row["extra_metadata_json"],
                )
            ):
                return False
            expected_index += 1
            previous_hash = row["block_hash"]
        return True

    def _insert_event(
        self,
        connection: sqlite3.Connection,
        actor_id: str,
        patient_id: str,
        action_type: str,
        payload_sha256: str,
        encounter_id: Optional[str],
        tx_id: Optional[str],
        timestamp_utc: Optional[str] = None,
        extra_metadata: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        for field_value, field_name in (
            (actor_id, "actor_id"),
            (patient_id, "patient_id"),
            (action_type, "action_type"),
        ):
            self._validate_id(field_value, field_name)
        stored_patient_id = patient_token(patient_id)
        normalized_encounter = self._validate_id(
            encounter_id or "", "encounter_id", allow_empty=True
        )
        if not self._chain_intact(connection):
            raise RuntimeError("SQLite ledger hash chain is not intact.")
        transaction_id = self._validate_id(
            tx_id or f"tx_{uuid.uuid4().hex}", "tx_id"
        )
        timestamp = timestamp_utc or _utc_now()
        try:
            parsed_timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError("timestamp_utc must be an ISO-8601 timestamp.") from error
        if parsed_timestamp.tzinfo is None:
            raise ValueError("timestamp_utc must include a timezone.")
        timestamp = parsed_timestamp.astimezone(timezone.utc).isoformat()
        metadata = dict(extra_metadata or {})
        permitted_metadata = {"scope", "expiry_utc", "required_scope"}
        if set(metadata) - permitted_metadata:
            raise ValueError("Unsupported ledger metadata field.")
        metadata_json = json.dumps(
            metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        if len(payload_sha256) != 64:
            raise ValueError("payload_sha256 must be a 64-character SHA-256 digest.")
        try:
            int(payload_sha256, 16)
        except ValueError as error:
            raise ValueError("payload_sha256 must be a 64-character SHA-256 digest.") from error

        latest = connection.execute(
            "SELECT block_index, block_hash FROM ledger_blocks "
            "ORDER BY block_index DESC LIMIT 1"
        ).fetchone()
        block_index = int(latest["block_index"]) + 1 if latest else 1
        previous_hash = latest["block_hash"] if latest else _ZERO_HASH
        block_hash = self._hash_block(
            block_index,
            transaction_id,
            actor_id,
            stored_patient_id,
            action_type,
            timestamp,
            payload_sha256.lower(),
            previous_hash,
            normalized_encounter,
            3,
            metadata_json,
        )
        connection.execute(
            "INSERT INTO ledger_blocks "
            "(block_index, tx_id, actor_id, patient_id, encounter_id, action_type, "
            "timestamp_utc, payload_sha256, prev_block_hash, block_hash, hash_version, "
            "extra_metadata_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                block_index,
                transaction_id,
                actor_id,
                stored_patient_id,
                normalized_encounter,
                action_type,
                timestamp,
                payload_sha256.lower(),
                previous_hash,
                block_hash,
                3,
                metadata_json,
            ),
        )
        return {
            "block_index": block_index,
            "tx_id": transaction_id,
            "actor_id": actor_id,
            "patient_id": stored_patient_id,
            "encounter_id": normalized_encounter,
            "action_type": action_type,
            "timestamp_utc": timestamp,
            "payload_sha256": payload_sha256.lower(),
            "prev_block_hash": previous_hash,
            "block_hash": block_hash,
            "hash_version": 3,
            "extra_metadata_json": metadata_json,
        }

    def import_legacy_records(self, records: list[dict[str, Any]]) -> None:
        """Migrate validated metadata-only JSONL blocks into a fresh SQLite chain."""
        if not records:
            return
        with self._lock:
            with self._connection() as connection:
                connection.execute("BEGIN IMMEDIATE")
                if connection.execute(
                    "SELECT 1 FROM ledger_blocks LIMIT 1"
                ).fetchone():
                    raise RuntimeError("Legacy records can only be imported into an empty ledger.")
                fields = {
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
                }
                for record in records:
                    self._insert_event(
                        connection,
                        record["actor_id"],
                        record["patient_id"],
                        record["action_type"],
                        record["payload_sha256"],
                        record.get("encounter_id"),
                        record["tx_id"],
                        record["timestamp_utc"],
                        {
                            key: value
                            for key, value in record.items()
                            if key not in fields
                        },
                    )

    def logEvent(
        self,
        actor_id: str,
        patient_id: str,
        action_type: str,
        offchain_payload: Any,
        encounter_id: Optional[str] = None,
        tx_id: Optional[str] = None,
        timestamp_utc: Optional[str] = None,
        extra_metadata: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        payload_sha256 = self.compute_canonical_sha256(offchain_payload)
        with self._lock:
            with self._connection() as connection:
                connection.execute("BEGIN IMMEDIATE")
                return self._insert_event(
                    connection,
                    actor_id,
                    patient_id,
                    action_type,
                    payload_sha256,
                    encounter_id,
                    tx_id,
                    timestamp_utc,
                    extra_metadata,
                )

    def verifyEvent(self, tx_id: str, current_offchain_payload: Any) -> dict[str, Any]:
        tx_id = self._validate_id(tx_id, "tx_id")
        recomputed_sha256 = self.compute_canonical_sha256(current_offchain_payload)
        with self._lock:
            with self._connection() as connection:
                chain_intact = self._chain_intact(connection)
                row = connection.execute(
                    "SELECT payload_sha256 FROM ledger_blocks WHERE tx_id = ?",
                    (tx_id,),
                ).fetchone()
        if row is None:
            raise KeyError(f"Ledger transaction {tx_id!r} was not found.")
        on_chain_sha256 = row["payload_sha256"]
        verified = chain_intact and on_chain_sha256 == recomputed_sha256
        result = {
            "verified": verified,
            "alert_triggered": not verified,
            "alert_code": None if verified else "HASH_MISMATCH_SECURITY_ALERT",
            "tx_id": tx_id,
            "on_chain_sha256": on_chain_sha256,
            "recomputed_sha256": recomputed_sha256,
            "chain_intact": chain_intact,
        }
        if not verified:
            result["details"] = "Off-chain clinical record altered post-approval"
        return result

    def _set_permission(
        self,
        actor_id: str,
        patient_id: str,
        scope: str,
        expiry_utc: Optional[str],
        active: bool,
        updated_tx_id: str,
    ) -> None:
        with self._lock:
            with self._connection() as connection:
                connection.execute(
                    "INSERT INTO rbac_permissions "
                    "(actor_id, patient_id, scope, expiry_utc, active, updated_tx_id) "
                    "VALUES (?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(actor_id, patient_id) DO UPDATE SET "
                    "scope=excluded.scope, expiry_utc=excluded.expiry_utc, "
                    "active=excluded.active, updated_tx_id=excluded.updated_tx_id",
                    (
                        actor_id,
                        patient_token(patient_id),
                        scope,
                        expiry_utc,
                        int(active),
                        updated_tx_id,
                    ),
                )

    def grantAccess(
        self,
        actor_id: str,
        patient_id: str,
        scope: str = "READ_WRITE",
        expiry_utc: Optional[str] = None,
    ) -> dict[str, Any]:
        self._validate_id(actor_id, "actor_id")
        self._validate_id(patient_id, "patient_id")
        normalized_scope = str(scope).upper()
        if normalized_scope not in _VALID_SCOPES:
            raise ValueError("scope must be READ, WRITE, or READ_WRITE.")
        expiry = _expiry_timestamp(expiry_utc)
        normalized_expiry = expiry.isoformat() if expiry else None
        payload = {"scope": normalized_scope, "expiry_utc": normalized_expiry}
        with self._lock:
            with self._connection() as connection:
                connection.execute("BEGIN IMMEDIATE")
                tx_id = f"grant_{uuid.uuid4().hex}"
                block = self._insert_event(
                    connection,
                    actor_id,
                    patient_id,
                    "ACCESS_GRANTED",
                    self.compute_canonical_sha256(payload),
                    None,
                    tx_id,
                )
                connection.execute(
                    "INSERT INTO rbac_permissions "
                    "(actor_id, patient_id, scope, expiry_utc, active, updated_tx_id) "
                    "VALUES (?, ?, ?, ?, 1, ?) "
                    "ON CONFLICT(actor_id, patient_id) DO UPDATE SET "
                    "scope=excluded.scope, expiry_utc=excluded.expiry_utc, "
                    "active=1, updated_tx_id=excluded.updated_tx_id",
                    (
                        actor_id,
                        patient_token(patient_id),
                        normalized_scope,
                        normalized_expiry,
                        tx_id,
                    ),
                )
                return block

    def revokeAccess(self, actor_id: str, patient_id: str) -> dict[str, Any]:
        self._validate_id(actor_id, "actor_id")
        self._validate_id(patient_id, "patient_id")
        with self._lock:
            with self._connection() as connection:
                connection.execute("BEGIN IMMEDIATE")
                tx_id = f"revoke_{uuid.uuid4().hex}"
                block = self._insert_event(
                    connection,
                    actor_id,
                    patient_id,
                    "ACCESS_REVOKED",
                    self.compute_canonical_sha256({"revoked": True}),
                    None,
                    tx_id,
                )
                connection.execute(
                    "UPDATE rbac_permissions SET active=0, updated_tx_id=? "
                    "WHERE actor_id=? AND patient_id=?",
                    (tx_id, actor_id, patient_token(patient_id)),
                )
                return block

    def checkAccess(
        self,
        actor_id: str,
        patient_id: str,
        required_scope: str = "READ",
        log_audit: bool = True,
    ) -> bool:
        self._validate_id(actor_id, "actor_id")
        self._validate_id(patient_id, "patient_id")
        scope = str(required_scope).upper()
        if scope not in {"READ", "WRITE"}:
            raise ValueError("required_scope must be READ or WRITE.")
        stored_patient_id = patient_token(patient_id)
        with self._lock:
            with self._connection() as connection:
                if log_audit:
                    connection.execute("BEGIN IMMEDIATE")
                permission = connection.execute(
                    "SELECT scope, expiry_utc, active FROM rbac_permissions "
                    "WHERE actor_id=? AND patient_id=?",
                    (actor_id, stored_patient_id),
                ).fetchone()
                if permission is None:
                    permission = connection.execute(
                        "SELECT scope, expiry_utc, active FROM rbac_permissions "
                        "WHERE actor_id=? AND patient_id=?",
                        (actor_id, patient_id),
                    ).fetchone()
                allowed = bool(
                    permission
                    and permission["active"]
                    and permission["scope"] in {scope, "READ_WRITE"}
                    and (
                        not permission["expiry_utc"]
                        or _expiry_timestamp(permission["expiry_utc"])
                        > datetime.now(timezone.utc)
                    )
                )
                temporary_scope = self._temporary_permissions.get(
                    (actor_id, stored_patient_id)
                )
                if not allowed and temporary_scope in {scope, "READ_WRITE"}:
                    allowed = True
                if log_audit:
                    self._insert_event(
                        connection,
                        actor_id,
                        patient_id,
                        "ACCESS_CHECKED",
                        self.compute_canonical_sha256(
                            {"required_scope": scope, "allowed": allowed}
                        ),
                        None,
                        f"check_{uuid.uuid4().hex}",
                    )
                return allowed

    def grantTemporaryAccess(
        self,
        actor_id: str,
        patient_id: str,
        scope: str = "READ_WRITE",
    ) -> None:
        """Grant process-local demo access without writing to SQLite."""
        self._validate_id(actor_id, "actor_id")
        self._validate_id(patient_id, "patient_id")
        normalized_scope = str(scope).upper()
        if normalized_scope not in _VALID_SCOPES:
            raise ValueError("scope must be READ, WRITE, or READ_WRITE.")
        with self._lock:
            self._temporary_permissions[(actor_id, patient_token(patient_id))] = (
                normalized_scope
            )

    def revokeTemporaryAccess(self, actor_id: str, patient_id: str) -> None:
        self._validate_id(actor_id, "actor_id")
        self._validate_id(patient_id, "patient_id")
        with self._lock:
            self._temporary_permissions.pop(
                (actor_id, patient_token(patient_id)), None
            )

    def log_event(
        self,
        actor_id: str,
        patient_id: str,
        action_type: str,
        offchain_payload: Any,
        encounter_id: Optional[str] = None,
        tx_id: Optional[str] = None,
    ) -> dict[str, Any]:
        return self.logEvent(
            actor_id, patient_id, action_type, offchain_payload, encounter_id, tx_id
        )

    def verify_event(self, tx_id: str, current_offchain_payload: Any) -> dict[str, Any]:
        return self.verifyEvent(tx_id, current_offchain_payload)

    def grant_access(
        self,
        actor_id: str,
        patient_id: str,
        scope: str = "READ_WRITE",
        expiry_utc: Optional[str] = None,
    ) -> dict[str, Any]:
        return self.grantAccess(actor_id, patient_id, scope, expiry_utc)

    def revoke_access(self, actor_id: str, patient_id: str) -> dict[str, Any]:
        return self.revokeAccess(actor_id, patient_id)

    def check_access(
        self,
        actor_id: str,
        patient_id: str,
        required_scope: str = "READ",
        log_audit: bool = True,
    ) -> bool:
        return self.checkAccess(actor_id, patient_id, required_scope, log_audit)

    def verify_chain(self) -> bool:
        with self._lock:
            with self._connection() as connection:
                return self._chain_intact(connection)

    def list_ledger(self) -> list[dict[str, Any]]:
        with self._lock:
            with self._connection() as connection:
                rows = connection.execute(
                    "SELECT * FROM ledger_blocks ORDER BY block_index"
                )
                return [dict(row) for row in rows]

    def list_rbac_state(self) -> list[dict[str, Any]]:
        with self._lock:
            with self._connection() as connection:
                rows = connection.execute(
                    "SELECT actor_id, patient_id, scope, expiry_utc, active "
                    "FROM rbac_permissions ORDER BY actor_id, patient_id"
                )
                return [
                    {**dict(row), "active": bool(row["active"])}
                    for row in rows
                ]


def _system_ram_gb() -> float:
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("GlobalMemoryStatusEx failed.")
        return status.ullTotalPhys / (1024 ** 3)
    pages = os.sysconf("SC_PHYS_PAGES")
    page_size = os.sysconf("SC_PAGE_SIZE")
    return pages * page_size / (1024 ** 3)


def detect_ledger_backend() -> dict[str, Any]:
    """Select Fabric only when RAM, Docker, and a live Fabric test-network are ready."""
    try:
        ram_gb = round(_system_ram_gb(), 2)
    except (AttributeError, OSError, ValueError):
        ram_gb = 0.0
    docker = shutil.which("docker")
    if docker is None:
        return {
            "backend": "SQLITE_APPEND_ONLY_LEDGER",
            "ram_gb": ram_gb,
            "docker_fabric_ready": False,
            "reason": "Docker CLI is unavailable; using the local SQLite ledger.",
        }
    try:
        daemon = subprocess.run(
            [docker, "info"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if daemon.returncode != 0:
            raise RuntimeError("Docker daemon is not reachable.")
        containers = subprocess.run(
            [docker, "ps", "--format", "{{.Names}}"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if containers.returncode != 0:
            raise RuntimeError("Docker could not list running containers.")
        names = [name.strip() for name in containers.stdout.splitlines() if name.strip()]
        peer = next((name for name in names if name.startswith("peer0.")), None)
        orderer = next((name for name in names if name.startswith("orderer.")), None)
        if peer is None or orderer is None:
            raise RuntimeError("No active fabric-samples test-network peer and orderer.")
        peer_probe = subprocess.run(
            [docker, "exec", peer, "peer", "version"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if peer_probe.returncode == 0:
            fabric_interface = "peer CLI"
        else:
            gateway_address = os.environ.get("ANA_FABRIC_GATEWAY_ADDRESS", "")
            gateway_command = os.environ.get("ANA_FABRIC_GATEWAY_COMMAND", "")
            try:
                command_parts = shlex.split(gateway_command)
                if not command_parts or not (
                    Path(command_parts[0]).is_file()
                    or shutil.which(command_parts[0])
                ):
                    raise ValueError("A reachable gateway command adapter is required.")
                host, port_text = gateway_address.rsplit(":", 1)
                with socket.create_connection(
                    (host.strip("[]"), int(port_text)), timeout=2
                ):
                    pass
            except (OSError, ValueError):
                raise RuntimeError(
                    "Neither the Fabric peer CLI nor configured gateway is reachable."
                )
            fabric_interface = "gateway"
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        return {
            "backend": "SQLITE_APPEND_ONLY_LEDGER",
            "ram_gb": ram_gb,
            "docker_fabric_ready": False,
            "reason": f"{error} Using the local SQLite ledger.",
        }

    if ram_gb < 16:
        return {
            "backend": "SQLITE_APPEND_ONLY_LEDGER",
            "ram_gb": ram_gb,
            "docker_fabric_ready": True,
            "reason": "Fabric is reachable, but 16 GB RAM is required; using SQLite.",
        }
    return {
        "backend": "FABRIC_TEST_NETWORK",
        "ram_gb": ram_gb,
        "docker_fabric_ready": True,
        "reason": (
            f"16+ GB RAM and the Fabric test-network {fabric_interface} are reachable."
        ),
        **(
            {"fabric_peer_container": peer}
            if fabric_interface == "peer CLI"
            else {}
        ),
    }


__all__ = ["SQLiteAppendOnlyLedger", "detect_ledger_backend"]
