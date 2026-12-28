"""Persistent zero-PHI audit ledger, RBAC gate, and encrypted payload vault."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import secrets
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .sqlite_ledger import SQLiteAppendOnlyLedger, patient_token, detect_ledger_backend


_ZERO_HASH = "0" * 64
_ID_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
)
_LOCKS: Dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()
_BACKEND_PROBE_LOCK = threading.Lock()
_BACKEND_PROBE_RESULT: Optional[Dict[str, Any]] = None


def _cached_backend_probe() -> Dict[str, Any]:
    global _BACKEND_PROBE_RESULT
    with _BACKEND_PROBE_LOCK:
        if _BACKEND_PROBE_RESULT is None:
            _BACKEND_PROBE_RESULT = detect_ledger_backend()
        return dict(_BACKEND_PROBE_RESULT)


class LedgerIntegrityError(RuntimeError):
    """Raised when an existing ledger cannot safely accept another block."""


def _lock_for(path: Path) -> threading.RLock:
    key = str(path.resolve())
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.RLock())


def _validate_id(value: str, field: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not value and not allow_empty):
        raise ValueError(f"{field} must be a non-empty string.")
    if value and (len(value) > 128 or any(char not in _ID_CHARS for char in value)):
        raise ValueError(f"{field} contains unsupported characters.")
    return value


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _expiry_timestamp(value: Optional[str]) -> Optional[datetime]:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expiry_utc must be an ISO-8601 timestamp or None.")
    try:
        expiry = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("expiry_utc must be an ISO-8601 timestamp.") from error
    if expiry.tzinfo is None:
        raise ValueError("expiry_utc must include a timezone.")
    return expiry.astimezone(timezone.utc)


class CryptographicAuditLedger:
    """Append-only local hash chain with optional Fabric command adapters."""

    def __init__(
        self,
        ledger_dir: Optional[os.PathLike[str] | str] = None,
        *,
        fabric_peer_command: Optional[str | Sequence[str]] = None,
        fabric_gateway_command: Optional[str | Sequence[str]] = None,
    ):
        project_root = Path(__file__).resolve().parents[1]
        self.ledger_dir = Path(ledger_dir) if ledger_dir else project_root / "ledger_store"
        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.ledger_dir / "audit_ledger.jsonl"
        self.rbac_path = self.ledger_dir / "rbac_state.json"
        self.queue_state_path = self.ledger_dir / "mcp_queue_state.json"
        self.tamper_alert_path = self.ledger_dir / "tamper_alerts.jsonl"
        self.sqlite_ledger = SQLiteAppendOnlyLedger(self.ledger_dir)
        self._lock = _lock_for(self.ledger_path)
        self._peer_command = self._command(
            fabric_peer_command or os.environ.get("ANA_FABRIC_PEER_COMMAND")
        )
        self._gateway_command = self._command(
            fabric_gateway_command or os.environ.get("ANA_FABRIC_GATEWAY_COMMAND")
        )
        self.backend_info = _cached_backend_probe()
        self._fabric_auto = False
        if (
            self._peer_command is None
            and self._gateway_command is None
            and self.backend_info["backend"] == "FABRIC_TEST_NETWORK"
        ):
            peer_container = self.backend_info.get("fabric_peer_container")
            if peer_container:
                self._peer_command = ["docker", "exec", peer_container, "peer"]
                self._fabric_auto = True
        if not self.sqlite_ledger.list_ledger():
            existing_records = self._records()
            if existing_records:
                if not self._chain_intact(existing_records):
                    raise LedgerIntegrityError(
                        "Existing JSONL ledger is corrupt; refusing SQLite migration."
                    )
                self.sqlite_ledger.import_legacy_records(existing_records)

    @staticmethod
    def _command(value: Optional[str | Sequence[str]]) -> Optional[list[str]]:
        if value is None:
            return None
        if isinstance(value, str):
            command = shlex.split(value)
        else:
            command = [str(part) for part in value]
        if not command:
            raise ValueError("Fabric command must not be empty.")
        return command

    @staticmethod
    def compute_canonical_sha256(payload: Any) -> str:
        serialized = json.dumps(
            payload, sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    @staticmethod
    def _block_hash(block: Mapping[str, Any]) -> str:
        unhashed = {key: value for key, value in block.items() if key != "block_hash"}
        serialized = json.dumps(
            unhashed, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _records(self) -> list[Dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        records: list[Dict[str, Any]] = []
        with self.ledger_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as error:
                    raise LedgerIntegrityError(
                        f"Invalid ledger JSON on line {line_number}."
                    ) from error
                if not isinstance(value, dict):
                    raise LedgerIntegrityError(
                        f"Ledger line {line_number} is not an object."
                    )
                records.append(value)
        return records

    def _chain_intact(self, records: Optional[list[Dict[str, Any]]] = None) -> bool:
        try:
            blocks = self._records() if records is None else records
        except LedgerIntegrityError:
            return False
        previous = _ZERO_HASH
        for index, block in enumerate(blocks):
            if (
                block.get("block_index") != index
                or block.get("prev_block_hash") != previous
                or block.get("block_hash") != self._block_hash(block)
            ):
                return False
            previous = block["block_hash"]
        return True

    def _replicas_match(self, records: list[Dict[str, Any]]) -> bool:
        sqlite_records = self.sqlite_ledger.list_ledger()
        sqlite_positions = {
            record["tx_id"]: (position, record)
            for position, record in enumerate(sqlite_records)
        }
        previous_position = -1
        shared_fields = (
            "tx_id",
            "actor_id",
            "patient_id",
            "action_type",
            "payload_sha256",
        )
        block_fields = {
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
            match = sqlite_positions.get(record.get("tx_id"))
            if match is None:
                return False
            position, sqlite_record = match
            if position <= previous_position:
                return False
            previous_position = position
            if any(
                record.get(field) != sqlite_record.get(field)
                for field in shared_fields
            ):
                return False
            if (record.get("encounter_id") or "") != (
                sqlite_record.get("encounter_id") or ""
            ):
                return False
            if (
                sqlite_record.get("hash_version", 1) >= 2
                and record.get("timestamp_utc") != sqlite_record.get("timestamp_utc")
            ):
                return False
            if sqlite_record.get("hash_version", 1) >= 3:
                try:
                    sqlite_metadata = json.loads(
                        sqlite_record.get("extra_metadata_json", "{}")
                    )
                except (TypeError, json.JSONDecodeError):
                    return False
                jsonl_metadata = {
                    key: value
                    for key, value in record.items()
                    if key not in block_fields
                }
                if not isinstance(sqlite_metadata, dict) or (
                    jsonl_metadata != sqlite_metadata
                ):
                    return False
        return True

    def verify_chain(self) -> bool:
        with self._lock:
            try:
                records = self._records()
            except LedgerIntegrityError:
                return False
            return (
                self._chain_intact(records)
                and self.sqlite_ledger.verify_chain()
                and self._replicas_match(records)
            )

    def _atomic_write_json(self, path: Path, value: Any) -> None:
        temp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=path.parent, delete=False
            ) as file:
                temp_path = file.name
                json.dump(value, file, sort_keys=True, separators=(",", ":"))
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp_path, path)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    def _fabric_dispatch(
        self, action_type: str, event: Mapping[str, Any]
    ) -> str:
        gateway = self._gateway_command
        peer = self._peer_command

        function = {
            "ACCESS_GRANTED": "GrantAccess",
            "ACCESS_REVOKED": "RevokeAccess",
            "ACCESS_CHECKED": "CheckAccess",
        }.get(action_type, "LogEvent")
        if action_type == "ACCESS_CHECKED":
            function = "LogEvent"
        if function == "GrantAccess":
            args = [
                event["actor_id"],
                event["patient_id"],
                str(event.get("scope", "READ_WRITE")),
                str(event.get("expiry_utc") or ""),
            ]
        elif function in {"RevokeAccess", "CheckAccess"}:
            args = [event["actor_id"], event["patient_id"]]
        else:
            args = [
                event["tx_id"],
                event["actor_id"],
                event["patient_id"],
                event.get("encounter_id", ""),
                action_type,
                event["timestamp_utc"],
                event["payload_sha256"],
            ]

        envelope = {
            "channel": os.environ.get("ANA_FABRIC_CHANNEL", "ana-channel"),
            "chaincode": os.environ.get("ANA_FABRIC_CHAINCODE", "clinical-audit"),
            "function": function,
            "args": args,
        }
        if gateway:
            command = list(gateway)
            runner_input = json.dumps(envelope, separators=(",", ":"))
            backend = "fabric_gateway"
        elif peer:
            command = [
                *peer,
                "chaincode",
                "invoke",
                *shlex.split(os.environ.get("ANA_FABRIC_PEER_ARGS", "")),
                "-C",
                envelope["channel"],
                "-n",
                envelope["chaincode"],
                "-c",
                json.dumps(
                    {"function": function, "Args": args},
                    separators=(",", ":"),
                ),
            ]
            runner_input = None
            backend = "fabric_cli"
        else:
            return "local_sha256"

        executable = command[0]
        if not (Path(executable).is_file() or shutil.which(executable)):
            if self._fabric_auto:
                return "sqlite_append_only_ledger"
            return "local_sha256"
        try:
            result = subprocess.run(
                command,
                input=runner_input,
                capture_output=True,
                text=True,
                timeout=float(os.environ.get("ANA_FABRIC_TIMEOUT_SECONDS", "15")),
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as error:
            if self._fabric_auto:
                return "sqlite_append_only_ledger"
            raise RuntimeError(f"Fabric {backend} dispatch failed.") from error
        if result.returncode != 0:
            if self._fabric_auto:
                return "sqlite_append_only_ledger"
            raise RuntimeError(
                f"Fabric {backend} dispatch failed: "
                f"{(result.stderr or result.stdout).strip()}"
            )
        return backend

    def _fabric_check_access(self, actor_id: str, patient_id: str) -> Optional[bool]:
        gateway = self._gateway_command
        peer = self._peer_command
        if gateway is None and peer is None:
            return None
        envelope = {
            "channel": os.environ.get("ANA_FABRIC_CHANNEL", "ana-channel"),
            "chaincode": os.environ.get("ANA_FABRIC_CHAINCODE", "clinical-audit"),
            "function": "CheckAccess",
            "args": [actor_id, patient_id],
        }
        if gateway is not None:
            command = list(gateway)
            runner_input = json.dumps(envelope, separators=(",", ":"))
        else:
            command = [
                *peer,
                "chaincode",
                "query",
                *shlex.split(os.environ.get("ANA_FABRIC_PEER_ARGS", "")),
                "-C",
                envelope["channel"],
                "-n",
                envelope["chaincode"],
                "-c",
                json.dumps(
                    {"function": "CheckAccess", "Args": envelope["args"]},
                    separators=(",", ":"),
                ),
            ]
            runner_input = None
        executable = command[0]
        if not (Path(executable).is_file() or shutil.which(executable)):
            return None
        try:
            result = subprocess.run(
                command,
                input=runner_input,
                capture_output=True,
                text=True,
                timeout=float(os.environ.get("ANA_FABRIC_TIMEOUT_SECONDS", "15")),
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as error:
            if self._fabric_auto:
                return None
            raise RuntimeError("Fabric access check failed.") from error
        if result.returncode != 0:
            if self._fabric_auto:
                return None
            raise RuntimeError(
                f"Fabric access check failed: "
                f"{(result.stderr or result.stdout).strip()}"
            )
        output = result.stdout.strip()
        try:
            decoded = json.loads(output)
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, bool):
            return decoded
        if isinstance(decoded, Mapping) and isinstance(decoded.get("allowed"), bool):
            return decoded["allowed"]
        matches = re.findall(r'(?i)(?:payload\s*:\s*)["\']?(true|false)["\']?', output)
        if matches:
            return matches[-1].lower() == "true"
        if output.lower() in {"true", "false"}:
            return output.lower() == "true"
        if self._fabric_auto:
            return None
        raise RuntimeError("Fabric CheckAccess did not return a parseable boolean.")

    def _append_event(
        self,
        *,
        actor_id: str,
        patient_id: str,
        action_type: str,
        payload: Any,
        encounter_id: Optional[str] = None,
        extra_metadata: Optional[Mapping[str, Any]] = None,
    ) -> tuple[Dict[str, Any], str]:
        _validate_id(actor_id, "actor_id")
        _validate_id(patient_id, "patient_id")
        _validate_id(action_type, "action_type")
        normalized_encounter = _validate_id(
            encounter_id or "", "encounter_id", allow_empty=True
        )
        with self._lock:
            records = self._records()
            if not self._chain_intact(records):
                raise LedgerIntegrityError("Ledger hash chain is not intact.")
            tx_id = f"tx_{uuid.uuid4().hex}"
            block: Dict[str, Any] = {
                "tx_id": tx_id,
                "actor_id": actor_id,
                "patient_id": patient_token(patient_id),
                "encounter_id": normalized_encounter,
                "action_type": action_type,
                "timestamp_utc": _utc_now(),
                "payload_sha256": self.compute_canonical_sha256(payload),
                "prev_block_hash": records[-1]["block_hash"] if records else _ZERO_HASH,
                "block_index": len(records),
            }
            if extra_metadata:
                permitted_metadata = {"scope", "expiry_utc", "required_scope"}
                if set(extra_metadata) - permitted_metadata:
                    raise ValueError("Unsupported ledger metadata field.")
                block.update(extra_metadata)
            if not self._replicas_match(records):
                raise LedgerIntegrityError(
                    "JSONL and SQLite ledger records do not match."
                )
            backend = self._fabric_dispatch(action_type, block)
            self.sqlite_ledger.logEvent(
                actor_id=actor_id,
                patient_id=patient_id,
                action_type=action_type,
                offchain_payload=payload,
                encounter_id=normalized_encounter or None,
                tx_id=tx_id,
                timestamp_utc=block["timestamp_utc"],
                extra_metadata=extra_metadata,
            )
            if backend == "local_sha256":
                backend = "sqlite_append_only_ledger"
            block["block_hash"] = self._block_hash(block)
            with self.ledger_path.open("a", encoding="utf-8", newline="\n") as file:
                file.write(
                    json.dumps(
                        block, sort_keys=True, separators=(",", ":"), ensure_ascii=False
                    )
                    + "\n"
                )
                file.flush()
                os.fsync(file.fileno())
            return block, backend

    def anchor_event(
        self,
        actor_id: str,
        patient_id: str,
        action_type: str,
        offchain_payload: Any,
        encounter_id: Optional[str] = None,
        async_mode: bool = True,
    ) -> Dict[str, Any]:
        started = time.perf_counter()
        block, backend = self._append_event(
            actor_id=actor_id,
            patient_id=patient_id,
            encounter_id=encounter_id,
            action_type=action_type,
            payload=offchain_payload,
        )
        return {
            "tx_id": block["tx_id"],
            "payload_sha256": block["payload_sha256"],
            "block_index": block["block_index"],
            "backend_mode": backend,
            "commit_latency_ms": (time.perf_counter() - started) * 1000,
        }

    def grant_access(
        self,
        actor_id: str,
        patient_id: str,
        scope: str = "READ_WRITE",
        expiry_utc: Optional[str] = None,
    ) -> Dict[str, Any]:
        actor_id = _validate_id(actor_id, "actor_id")
        patient_id = _validate_id(patient_id, "patient_id")
        normalized_scope = str(scope).upper()
        if normalized_scope not in {"READ", "WRITE", "READ_WRITE"}:
            raise ValueError("scope must be READ, WRITE, or READ_WRITE.")
        expiry = _expiry_timestamp(expiry_utc)
        expiry_value = expiry.isoformat() if expiry else None
        block, backend = self._append_event(
            actor_id=actor_id,
            patient_id=patient_id,
            action_type="ACCESS_GRANTED",
            payload={
                "scope": normalized_scope,
                "expiry_utc": expiry_value,
            },
            extra_metadata={"scope": normalized_scope, "expiry_utc": expiry_value},
        )
        with self._lock:
            grants = self._read_json(self.rbac_path, [])
            grants = [
                grant
                for grant in grants
                if not (
                    grant["actor_id"] == actor_id
                    and grant["patient_id"] == patient_id
                    and grant["scope"] == normalized_scope
                )
            ]
            grants.append(
                {
                    "actor_id": actor_id,
                    "patient_id": patient_id,
                    "scope": normalized_scope,
                    "expiry_utc": expiry_value,
                    "active": True,
                }
            )
            self._atomic_write_json(self.rbac_path, grants)
        self.sqlite_ledger._set_permission(
            actor_id,
            patient_id,
            normalized_scope,
            expiry_value,
            True,
            block["tx_id"],
        )
        return {"tx_id": block["tx_id"], "backend_mode": backend}

    def revoke_access(self, actor_id: str, patient_id: str) -> Dict[str, Any]:
        actor_id = _validate_id(actor_id, "actor_id")
        patient_id = _validate_id(patient_id, "patient_id")
        with self._lock:
            grants = self._read_json(self.rbac_path, [])
            updated = [
                {**grant, "active": False}
                if grant.get("actor_id") == actor_id
                and grant.get("patient_id") == patient_id
                and grant.get("active")
                else grant
                for grant in grants
            ]
            self._atomic_write_json(self.rbac_path, updated)
        existing_permission = next(
            (
                permission
                for permission in self.sqlite_ledger.list_rbac_state()
                if permission["actor_id"] == actor_id
                and permission["patient_id"] == patient_id
            ),
            None,
        )
        block, backend = self._append_event(
            actor_id=actor_id,
            patient_id=patient_id,
            action_type="ACCESS_REVOKED",
            payload={"revoked": True},
        )
        if existing_permission is not None:
            self.sqlite_ledger._set_permission(
                actor_id,
                patient_id,
                existing_permission["scope"],
                existing_permission["expiry_utc"],
                False,
                block["tx_id"],
            )
        return {"tx_id": block["tx_id"], "backend_mode": backend}

    def check_access(
        self,
        actor_id: str,
        patient_id: str,
        required_scope: str = "READ",
    ) -> bool:
        actor_id = _validate_id(actor_id, "actor_id")
        patient_id = _validate_id(patient_id, "patient_id")
        scope = str(required_scope).upper()
        if scope not in {"READ", "WRITE"}:
            raise ValueError("required_scope must be READ or WRITE.")
        with self._lock:
            records = self._records()
            if not self._chain_intact(records):
                return False
            grants = self._read_json(self.rbac_path, [])
            now = datetime.now(timezone.utc)
            allowed = any(
                grant.get("active")
                and grant.get("actor_id") == actor_id
                and grant.get("patient_id") == patient_id
                and grant.get("scope") in {scope, "READ_WRITE"}
                and (
                    not grant.get("expiry_utc")
                    or (
                        _expiry_timestamp(grant["expiry_utc"]) is not None
                        and _expiry_timestamp(grant["expiry_utc"]) > now
                    )
                )
                for grant in grants
            )
            fabric_allowed = self._fabric_check_access(actor_id, patient_id)
            if fabric_allowed is not None:
                allowed = allowed and fabric_allowed
            self._append_event(
                actor_id=actor_id,
                patient_id=patient_id,
                action_type="ACCESS_CHECKED",
                payload={"required_scope": scope, "allowed": allowed},
                extra_metadata={"required_scope": scope},
            )
            return allowed

    def _read_json(self, path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def list_ledger(self) -> list[Dict[str, Any]]:
        with self._lock:
            return self._records()

    def list_rbac_state(self) -> list[Dict[str, Any]]:
        with self._lock:
            grants = self._read_json(self.rbac_path, [])
            now = datetime.now(timezone.utc)
            return [
                {
                    "actor_id": grant["actor_id"],
                    "patient_id": grant["patient_id"],
                    "scope": grant["scope"],
                    "expiry_utc": grant.get("expiry_utc"),
                    "active": bool(grant.get("active"))
                    and (
                        not grant.get("expiry_utc")
                        or _expiry_timestamp(grant["expiry_utc"]) > now
                    ),
                }
                for grant in grants
            ]

    def drain_mcp_audit_queue(
        self, audit_queue_path: os.PathLike[str] | str
    ) -> list[Dict[str, Any]]:
        queue_path = Path(audit_queue_path)
        if not queue_path.exists():
            return []
        with self._lock:
            queue_state = self._read_json(
                self.queue_state_path, {"anchored_event_ids": []}
            )
            anchored = set(queue_state.get("anchored_event_ids", []))
            receipts = []
            new_ids = []
            with queue_path.open("r", encoding="utf-8") as file:
                for line_number, line in enumerate(file, start=1):
                    if not line.strip():
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(
                            f"Invalid MCP audit JSON on line {line_number}."
                        ) from error
                    if not isinstance(event, Mapping):
                        raise ValueError(
                            f"MCP audit event on line {line_number} is not an object."
                        )
                    event_id = str(event.get("event_id") or "")
                    if not event_id:
                        raise ValueError(
                            f"MCP audit event on line {line_number} has no event_id."
                        )
                    if event_id in anchored:
                        continue
                    receipt = self.anchor_event(
                        actor_id=str(event.get("actor_id") or "unknown"),
                        patient_id=str(event.get("patient_id") or "unknown"),
                        encounter_id=str(event.get("encounter_id") or "") or None,
                        action_type=str(event.get("event_type") or "MCP_AUDIT_EVENT"),
                        offchain_payload=dict(event),
                        async_mode=False,
                    )
                    receipts.append(receipt)
                    new_ids.append(event_id)
                    anchored.add(event_id)
            if new_ids:
                self._atomic_write_json(
                    self.queue_state_path,
                    {"anchored_event_ids": sorted(anchored)},
                )
            return receipts

    def verify_record_integrity(
        self, tx_id: str, current_offchain_payload: Any
    ) -> Dict[str, Any]:
        with self._lock:
            try:
                records = self._records()
            except LedgerIntegrityError:
                records = []
                chain_intact = False
            else:
                chain_intact = (
                    self._chain_intact(records)
                    and self.sqlite_ledger.verify_chain()
                    and self._replicas_match(records)
                )
            block = next(
                (record for record in records if record.get("tx_id") == tx_id), None
            )
            sqlite_block = next(
                (
                    record
                    for record in self.sqlite_ledger.list_ledger()
                    if record.get("tx_id") == tx_id
                ),
                None,
            )
            if block is None and sqlite_block is None:
                raise KeyError(f"Ledger transaction {tx_id!r} was not found.")
            integrity_block = block or sqlite_block
            anchored_hash = (
                block.get("payload_sha256")
                if block
                else sqlite_block.get("payload_sha256") if sqlite_block else None
            )
            recomputed_hash = self.compute_canonical_sha256(current_offchain_payload)
            if sqlite_block is None:
                chain_intact = False
                sqlite_result = {"verified": False, "chain_intact": False}
            else:
                sqlite_result = self.sqlite_ledger.verifyEvent(
                    tx_id, current_offchain_payload
                )
            chain_intact = chain_intact and sqlite_result["chain_intact"]
            verified = bool(
                chain_intact
                and anchored_hash
                and secrets.compare_digest(anchored_hash, recomputed_hash)
                and sqlite_result["verified"]
            )
            alert = not verified
            if alert and chain_intact and integrity_block is not None:
                self._append_event(
                    actor_id="tier5_verifier",
                    patient_id=str(integrity_block.get("patient_id") or "unknown"),
                    encounter_id=str(integrity_block.get("encounter_id") or "") or None,
                    action_type="TAMPER_ALERT",
                    payload={
                        "tx_id": tx_id,
                        "anchored_sha256": anchored_hash,
                        "recomputed_sha256": recomputed_hash,
                    },
                )
            elif alert and not chain_intact:
                self._append_tamper_alert(
                    tx_id,
                    integrity_block,
                    anchored_hash,
                    recomputed_hash,
                )
            return {
                "verified": verified,
                "alert_triggered": alert,
                "chain_intact": chain_intact,
                "tx_id": tx_id,
                "anchored_sha256": anchored_hash,
                "recomputed_sha256": recomputed_hash,
                "alert_code": (
                    None if verified else "HASH_MISMATCH_SECURITY_ALERT"
                ),
            }

    def _append_tamper_alert(
        self,
        tx_id: str,
        block: Optional[Mapping[str, Any]],
        anchored_hash: Optional[str],
        recomputed_hash: str,
    ) -> None:
        alert = {
            "action_type": "TAMPER_ALERT",
            "timestamp_utc": _utc_now(),
            "tx_id": tx_id,
            "patient_id": str((block or {}).get("patient_id") or "unknown"),
            "anchored_sha256": anchored_hash,
            "recomputed_sha256": recomputed_hash,
            "chain_intact": False,
        }
        with self.tamper_alert_path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(
                json.dumps(alert, sort_keys=True, separators=(",", ":")) + "\n"
            )
            file.flush()
            os.fsync(file.fileno())

    def benchmark_ledger_throughput(self, num_transactions: int = 100) -> Dict[str, Any]:
        if isinstance(num_transactions, bool) or not isinstance(num_transactions, int):
            raise ValueError("num_transactions must be a positive integer.")
        if num_transactions < 1:
            raise ValueError("num_transactions must be a positive integer.")
        latencies = []
        started = time.perf_counter()
        receipts = []
        for index in range(num_transactions):
            result = self.anchor_event(
                "tier5_benchmark",
                "synthetic_benchmark",
                "BENCHMARK",
                {"sequence": index},
                async_mode=False,
            )
            latencies.append(result["commit_latency_ms"])
            receipts.append(result)
        self.flush()
        duration = max(time.perf_counter() - started, 1e-9)
        ordered = sorted(latencies)
        p95 = ordered[math.ceil(0.95 * len(ordered)) - 1]
        tamper_probe = self.verify_record_integrity(
            receipts[0]["tx_id"], {"sequence": -1}
        )
        return {
            "tps": num_transactions / duration,
            "mean_latency_ms": sum(latencies) / len(latencies),
            "p95_latency_ms": p95,
            "tamper_detection_accuracy": float(
                tamper_probe["alert_triggered"] and not tamper_probe["verified"]
            ),
        }

    def flush(self) -> None:
        """All commits are synchronously fsynced; retained for deterministic callers."""


class OffChainEncryptedVault:
    """AES-256-GCM encrypted storage for off-chain clinical payloads."""

    _MAGIC = b"ANA1"

    def __init__(self, ledger_dir: Optional[os.PathLike[str] | str] = None):
        root = Path(ledger_dir) if ledger_dir else (
            Path(__file__).resolve().parents[1] / "ledger_store"
        )
        root.mkdir(parents=True, exist_ok=True)
        self.root = root
        self.key_path = root / "vault.key"
        self.payload_dir = root / "offchain_payloads"
        self.payload_dir.mkdir(parents=True, exist_ok=True)
        self._lock = _lock_for(self.key_path)
        with self._lock:
            if not self.key_path.exists():
                key = AESGCM.generate_key(bit_length=256)
                temp_path = self.key_path.with_suffix(".tmp")
                with temp_path.open("wb") as file:
                    file.write(key)
                    file.flush()
                    os.fsync(file.fileno())
                try:
                    os.chmod(temp_path, 0o600)
                except OSError:
                    pass
                os.replace(temp_path, self.key_path)
            self._key = self.key_path.read_bytes()
        if len(self._key) != 32:
            raise ValueError("AES-256 vault key must contain exactly 32 bytes.")

    def encrypt_payload(self, payload: Any) -> str:
        plaintext = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        nonce = os.urandom(12)
        ciphertext = AESGCM(self._key).encrypt(nonce, plaintext, self._MAGIC)
        return base64.urlsafe_b64encode(self._MAGIC + nonce + ciphertext).decode("ascii")

    def decrypt_payload(self, encrypted_payload: str) -> Any:
        try:
            encoded = base64.urlsafe_b64decode(encrypted_payload.encode("ascii"))
        except (ValueError, UnicodeEncodeError) as error:
            raise ValueError("Encrypted payload is not valid base64.") from error
        if not encoded.startswith(self._MAGIC) or len(encoded) < 32:
            raise ValueError("Encrypted payload has an invalid envelope.")
        nonce = encoded[4:16]
        plaintext = AESGCM(self._key).decrypt(
            nonce, encoded[16:], self._MAGIC
        )
        return json.loads(plaintext.decode("utf-8"))

    def store_payload(self, tx_id: str, payload: Any) -> str:
        tx_id = _validate_id(tx_id, "tx_id")
        encrypted = self.encrypt_payload(payload)
        path = self.payload_dir / f"{tx_id}.enc"
        temp_path = path.with_suffix(".tmp")
        with temp_path.open("w", encoding="ascii") as file:
            file.write(encrypted)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp_path, path)
        return str(path)

    def load_payload(self, tx_id: str) -> Any:
        tx_id = _validate_id(tx_id, "tx_id")
        path = self.payload_dir / f"{tx_id}.enc"
        if not path.is_file():
            raise KeyError(f"No encrypted off-chain payload exists for {tx_id!r}.")
        return self.decrypt_payload(path.read_text(encoding="ascii"))


__all__ = [
    "CryptographicAuditLedger",
    "LedgerIntegrityError",
    "OffChainEncryptedVault",
    "SQLiteAppendOnlyLedger",
    "detect_ledger_backend",
]
