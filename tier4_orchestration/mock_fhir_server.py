"""Patient-scoped local FHIR store and mock Smart-on-FHIR endpoints."""

import csv
import hashlib
import json
import os
import re
import tempfile
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from flask import Blueprint, jsonify, request

from tier5_security.ledger_engine import CryptographicAuditLedger


DEFAULT_NURSE_ID = "Nurse_Auth_8841"
_PATIENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_RESOURCE_LISTS = {
    "Encounter": "encounters",
    "Observation": "observations",
    "DiagnosticReport": "diagnostic_reports",
    "MedicationRequest": "medication_requests",
    "DocumentReference": "document_references",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _safe_patient_id(patient_id: str) -> str:
    if not isinstance(patient_id, str) or not _PATIENT_ID_PATTERN.fullmatch(patient_id):
        raise ValueError("patient_id must contain 1-64 letters, digits, dots, underscores, or hyphens.")
    return patient_id


class MockSmartOnFHIRStore:
    """Persist longitudinal FHIR-like patient containers as local JSON files."""

    def __init__(self, storage_dir: Optional[os.PathLike[str] | str] = None):
        default_dir = Path(__file__).resolve().parents[1] / "fhir_store"
        self.storage_dir = Path(storage_dir) if storage_dir else default_dir
        ledger_dir = (
            self.storage_dir.parent / "ledger_store"
            if storage_dir is None
            else self.storage_dir / "ledger_store"
        )
        self.ledger = CryptographicAuditLedger(ledger_dir=ledger_dir)
        self.patients_dir = self.storage_dir / "patients"
        self.grants_path = self.storage_dir / "rbac_grants.json"
        self.audit_path = self.storage_dir / "audit_queue.jsonl"
        self.patients_dir.mkdir(parents=True, exist_ok=True)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _patient_path(self, patient_id: str) -> Path:
        return self.patients_dir / f"{_safe_patient_id(patient_id)}.json"

    def _read_json(self, path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def _write_json(self, path: Path, value: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=path.parent, delete=False
            ) as file:
                temp_path = file.name
                json.dump(value, file, ensure_ascii=False, indent=2)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp_path, path)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    def _read_container(self, patient_id: str) -> Dict[str, Any]:
        path = self._patient_path(patient_id)
        if not path.exists():
            raise KeyError(f"Patient {patient_id!r} was not found.")
        return self._read_json(path, {})

    def _save_container(self, container: Dict[str, Any]) -> None:
        self._write_json(
            self._patient_path(container["id"]),
            container,
        )

    def create_or_get_patient(
        self,
        patient_id: str,
        name_alias: str,
        demographics: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        patient_id = _safe_patient_id(patient_id)
        if not isinstance(name_alias, str) or not name_alias.strip():
            raise ValueError("name_alias must be a non-empty string.")
        with self._lock:
            path = self._patient_path(patient_id)
            if path.exists():
                return self._read_json(path, {})
            patient = {
                "resourceType": "Patient",
                "id": patient_id,
                "name": [{"use": "anonymous", "text": name_alias.strip()}],
                "demographics": dict(demographics or {}),
                "created_at": _utc_now(),
                "encounters": [],
                "observations": [],
                "diagnostic_reports": [],
                "medication_requests": [],
                "document_references": [],
            }
            self._save_container(patient)
            return patient

    def get_patient(self, patient_id: str) -> Dict[str, Any]:
        with self._lock:
            return self._read_container(patient_id)

    def list_patient_ids(self) -> list[str]:
        with self._lock:
            return sorted(path.stem for path in self.patients_dir.glob("*.json"))

    def start_encounter(
        self,
        patient_id: str,
        encounter_id: str,
        visit_type: str = "INPATIENT",
        ward: str = "Cardiology-Ward-B",
    ) -> Dict[str, Any]:
        patient_id = _safe_patient_id(patient_id)
        if not isinstance(encounter_id, str) or not encounter_id.strip():
            raise ValueError("encounter_id must be a non-empty string.")
        visit_type = visit_type.upper()
        if visit_type not in {"INPATIENT", "OUTPATIENT"}:
            raise ValueError("visit_type must be INPATIENT or OUTPATIENT.")
        with self._lock:
            container = self._read_container(patient_id)
            for existing in container["encounters"]:
                if existing["id"] == encounter_id:
                    return existing
            encounter = {
                "resourceType": "Encounter",
                "id": encounter_id,
                "subject": {"reference": f"Patient/{patient_id}"},
                "visit_type": visit_type,
                "status": "ACTIVE",
                "class": {"code": visit_type},
                "serviceProvider": {"display": ward},
                "period": {"start": _utc_now()},
            }
            container["encounters"].append(encounter)
            self._save_container(container)
            return encounter

    def close_encounter(self, patient_id: str, encounter_id: str) -> Dict[str, Any]:
        with self._lock:
            container = self._read_container(patient_id)
            encounter = self._find_encounter(container, encounter_id)
            if encounter["status"] != "DISCHARGED":
                encounter["status"] = "DISCHARGED"
                encounter.setdefault("period", {})["end"] = _utc_now()
                self._save_container(container)
            return encounter

    @staticmethod
    def _find_encounter(
        container: Mapping[str, Any], encounter_id: str
    ) -> Dict[str, Any]:
        for encounter in container.get("encounters", []):
            if encounter["id"] == encounter_id:
                return encounter
        raise KeyError(f"Encounter {encounter_id!r} was not found.")

    def get_active_encounter_id(self, patient_id: str) -> Optional[str]:
        with self._lock:
            container = self._read_container(patient_id)
            active = [
                encounter for encounter in container["encounters"]
                if encounter["status"] == "ACTIVE"
            ]
            return active[-1]["id"] if active else None

    def get_patient_container_summary(self, patient_id: str) -> Dict[str, Any]:
        with self._lock:
            container = self._read_container(patient_id)
            medications = list(container["medication_requests"])
            return {
                "patient": container,
                "encounters": list(container["encounters"]),
                "observations": list(container["observations"]),
                "diagnostic_reports": list(container["diagnostic_reports"]),
                "medications": medications,
                "active_medications": [
                    item for item in medications
                    if str(item.get("status", "")).lower() == "active"
                ],
                "historical_medications": [
                    item for item in medications
                    if str(item.get("status", "")).lower() != "active"
                ],
                "document_references": list(container["document_references"]),
            }

    def list_resources(self, resource_type: str, patient_id: str) -> list[Dict[str, Any]]:
        key = _RESOURCE_LISTS.get(resource_type)
        if key is None:
            raise ValueError(f"Unsupported FHIR resource type: {resource_type}")
        with self._lock:
            return list(self._read_container(patient_id)[key])

    def _append_resource(
        self, patient_id: str, resource_type: str, resource: Mapping[str, Any]
    ) -> Dict[str, Any]:
        key = _RESOURCE_LISTS.get(resource_type)
        if key is None:
            raise ValueError(f"Unsupported FHIR resource type: {resource_type}")
        with self._lock:
            container = self._read_container(patient_id)
            encounter = resource.get("encounter")
            if encounter is not None and not isinstance(encounter, Mapping):
                raise ValueError("encounter must be a FHIR reference object.")
            encounter_ref = encounter.get("reference") if encounter else None
            if encounter_ref:
                encounter_id = str(encounter_ref).rsplit("/", 1)[-1]
                encounter = self._find_encounter(container, encounter_id)
                if encounter["status"] == "DISCHARGED":
                    raise PermissionError("Writes to DISCHARGED encounters are blocked.")
            saved_resource = dict(resource)
            saved_resource.setdefault("resourceType", resource_type)
            saved_resource.setdefault("id", str(uuid.uuid4()))
            saved_resource["subject"] = {"reference": f"Patient/{patient_id}"}
            container[key].append(saved_resource)
            self._save_container(container)
            return saved_resource

    def add_observation(
        self, patient_id: str, encounter_id: str, observation: Mapping[str, Any]
    ) -> Dict[str, Any]:
        resource = dict(observation)
        resource["encounter"] = {"reference": f"Encounter/{encounter_id}"}
        return self._append_resource(patient_id, "Observation", resource)

    def add_diagnostic_report(
        self, patient_id: str, encounter_id: str, report: Mapping[str, Any]
    ) -> Dict[str, Any]:
        resource = dict(report)
        resource["encounter"] = {"reference": f"Encounter/{encounter_id}"}
        return self._append_resource(patient_id, "DiagnosticReport", resource)

    def add_medication_request(
        self,
        patient_id: str,
        encounter_id: str,
        medication: str,
        status: str = "active",
        authored_on: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not medication.strip():
            raise ValueError("medication must be non-empty.")
        return self._append_resource(
            patient_id,
            "MedicationRequest",
            {
                "status": status.lower(),
                "medicationCodeableConcept": {"text": medication.strip()},
                "authoredOn": authored_on or _utc_now(),
                "encounter": {"reference": f"Encounter/{encounter_id}"},
            },
        )

    def add_document_reference(
        self, patient_id: str, encounter_id: str, document: Mapping[str, Any]
    ) -> Dict[str, Any]:
        resource = dict(document)
        resource["encounter"] = {"reference": f"Encounter/{encounter_id}"}
        return self._append_resource(patient_id, "DocumentReference", resource)

    def grant_access(
        self,
        actor_id: str,
        patient_id: str,
        scope: str = "READ_WRITE",
        expiry_utc: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not isinstance(actor_id, str) or not actor_id.strip():
            raise ValueError("actor_id must be a non-empty string.")
        patient_id = _safe_patient_id(patient_id)
        scope = scope.upper()
        if scope not in {"READ", "WRITE", "READ_WRITE"}:
            raise ValueError("scope must be READ, WRITE, or READ_WRITE.")
        self.ledger.grant_access(actor_id, patient_id, scope, expiry_utc)
        with self._lock:
            grants = self._read_json(self.grants_path, [])
            grants = [
                grant for grant in grants
                if not (
                    grant["actor_id"] == actor_id
                    and grant["patient_id"] == patient_id
                    and grant["scope"] == scope
                )
            ]
            grant = {
                "actor_id": actor_id,
                "patient_id": patient_id,
                "scope": scope,
                "active": True,
                "granted_at": _utc_now(),
            }
            if expiry_utc is not None:
                grant["expiry_utc"] = expiry_utc
            grants.append(grant)
            self._write_json(self.grants_path, grants)
            return grant

    def revoke_access(
        self, actor_id: str, patient_id: str, scope: Optional[str] = None
    ) -> None:
        patient_id = _safe_patient_id(patient_id)
        with self._lock:
            grants = self._read_json(self.grants_path, [])
            changed = False
            for grant in grants:
                if (
                    grant["actor_id"] == actor_id
                    and grant["patient_id"] == patient_id
                    and (scope is None or grant["scope"] == scope.upper())
                    and grant["active"]
                ):
                    grant["active"] = False
                    grant["revoked_at"] = _utc_now()
                    changed = True
            if changed:
                self._write_json(self.grants_path, grants)
        self.ledger.revoke_access(actor_id, patient_id)
        if scope is not None:
            for grant in grants:
                if (
                    grant.get("active")
                    and grant.get("actor_id") == actor_id
                    and grant.get("patient_id") == patient_id
                ):
                    self.ledger.grant_access(
                        actor_id,
                        patient_id,
                        grant["scope"],
                        grant.get("expiry_utc"),
                    )

    def check_access(
        self, actor_id: str, patient_id: str, required_scope: str
    ) -> bool:
        patient_id = _safe_patient_id(patient_id)
        required_scope = required_scope.upper()
        if required_scope not in {"READ", "WRITE"}:
            raise ValueError("required_scope must be READ or WRITE.")
        if not isinstance(actor_id, str) or not actor_id.strip():
            raise PermissionError("actor_id must have an active grant.")
        with self._lock:
            grants = self._read_json(self.grants_path, [])
        ledger_permitted = self.ledger.check_access(
            actor_id, patient_id, required_scope
        )
        permitted_scopes = {required_scope, "READ_WRITE"}
        if ledger_permitted and any(
            grant.get("active")
            and grant.get("actor_id") == actor_id
            and grant.get("patient_id") == patient_id
            and grant.get("scope") in permitted_scopes
            and (
                not grant.get("expiry_utc")
                or datetime.fromisoformat(
                    grant["expiry_utc"].replace("Z", "+00:00")
                ).astimezone(timezone.utc) > datetime.now(timezone.utc)
            )
            for grant in grants
        ):
            return True
        raise PermissionError(
            f"Actor {actor_id!r} has no {required_scope} grant for patient {patient_id!r}."
        )

    def append_audit_event(self, event: Mapping[str, Any]) -> None:
        line = _canonical_json(dict(event)) + "\n"
        with self._lock:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_path.open("a", encoding="utf-8") as file:
                file.write(line)
                file.flush()
                os.fsync(file.fileno())

    def seed_default_data(
        self,
        limit: int = 100,
        source_csv: Optional[os.PathLike[str] | str] = None,
    ) -> Dict[str, Any]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be a non-negative integer.")
        now = datetime.now(timezone.utc)
        prior = (now - timedelta(days=14)).isoformat()

        patient = self.create_or_get_patient(
            "MRN48291",
            "Jonathan Harker",
            {"source": "synthetic", "history": ["hypertension"]},
        )
        self.start_encounter(
            "MRN48291", "ENC-2026-001", "OUTPATIENT", "Outpatient Clinic"
        )
        current = self.start_encounter(
            "MRN48291", "ENC-2026-002", "INPATIENT", "Cardiology-Ward-B"
        )
        patient = self.get_patient("MRN48291")
        prior_observations = [
            item for item in patient["observations"]
            if item.get("encounter", {}).get("reference", "").endswith("ENC-2026-001")
        ]
        if not prior_observations:
            with self._lock:
                container = self._read_container("MRN48291")
                prior_record = self._find_encounter(container, "ENC-2026-001")
                if prior_record["status"] == "DISCHARGED":
                    prior_record["status"] = "ACTIVE"
                    prior_record["period"].pop("end", None)
                    self._save_container(container)
        if not any(item.get("encounter", {}).get("reference", "").endswith("ENC-2026-001")
                   for item in patient["observations"]):
            self.add_observation(
                "MRN48291", "ENC-2026-001",
                self._vital("Blood pressure", "122/78", "mm[Hg]", prior),
            )
            self.add_observation(
                "MRN48291", "ENC-2026-001",
                self._vital("Heart rate", 74, "/min", prior),
            )
            self.add_medication_request(
                "MRN48291", "ENC-2026-001", "Aspirin 81 mg PO daily", authored_on=prior
            )
        self.close_encounter("MRN48291", "ENC-2026-001")
        with self._lock:
            container = self._read_container("MRN48291")
            self._find_encounter(container, "ENC-2026-001")["period"].update(
                {"start": prior, "end": prior}
            )
            self._save_container(container)
        if not any(item.get("encounter", {}).get("reference", "").endswith("ENC-2026-002")
                   for item in patient["observations"]):
            for label, value, unit in (
                ("Blood pressure", "165/95", "mm[Hg]"),
                ("Heart rate", 135, "/min"),
                ("Oxygen saturation", 89, "%"),
            ):
                self.add_observation(
                    "MRN48291", "ENC-2026-002", self._vital(label, value, unit, now.isoformat())
                )
            self.add_medication_request(
                "MRN48291", "ENC-2026-002", "Nitroglycerin 0.4 mg SL", authored_on=now.isoformat()
            )
            self.add_medication_request(
                "MRN48291", "ENC-2026-002", "Heparin 5000 unit IV bolus", authored_on=now.isoformat()
            )
            self.add_diagnostic_report(
                "MRN48291",
                "ENC-2026-002",
                {
                    "status": "final",
                    "code": {"text": "STAT ECG"},
                    "conclusion": "ST-segment elevation in V2-V4",
                    "effectiveDateTime": now.isoformat(),
                },
            )
        current["period"].setdefault("start", now.isoformat())
        with self._lock:
            container = self._read_container("MRN48291")
            self._find_encounter(container, "ENC-2026-002").update(current)
            self._save_container(container)

        self.create_or_get_patient(
            "MRN48292",
            "Synthetic Patient 48292",
            {"source": "synthetic"},
        )
        self.start_encounter("MRN48292", "ENC-2026-003", "OUTPATIENT", "Outpatient Clinic")
        for patient_id in ("MRN48291", "MRN48292"):
            self.grant_access(DEFAULT_NURSE_ID, patient_id, "READ_WRITE")

        imported_rows = 0
        source = Path(source_csv) if source_csv else Path(__file__).resolve().parents[1] / "MIMIC_IV_Trasncript.csv.xls"
        if source.is_file() and limit:
            with source.open("r", encoding="utf-8-sig", newline="") as file:
                for row_index, row in enumerate(csv.DictReader(file)):
                    if row_index >= limit:
                        break
                    imported_rows += 1
                    raw_subject = row.get("subject_id", "").strip()
                    raw_hadm = row.get("hadm_id", "").strip()
                    if not raw_subject or not raw_hadm:
                        continue
                    patient_id = "MIMIC-" + hashlib.sha256(raw_subject.encode("utf-8")).hexdigest()[:12]
                    encounter_id = "MIMIC-" + hashlib.sha256(raw_hadm.encode("utf-8")).hexdigest()[:12]
                    self.create_or_get_patient(
                        patient_id,
                        f"De-identified MIMIC Patient {patient_id[-6:]}",
                        {"source": "MIMIC-IV de-identified sample"},
                    )
                    self.start_encounter(
                        patient_id,
                        encounter_id,
                        "INPATIENT",
                        "Imported de-identified encounter",
                    )
                    medication = row.get("drug", "").strip()
                    if medication and medication.lower() not in {"nan", "none"}:
                        container = self.get_patient(patient_id)
                        exists = any(
                            item.get("encounter", {}).get("reference") == f"Encounter/{encounter_id}"
                            and item.get("medicationCodeableConcept", {}).get("text") == medication
                            for item in container["medication_requests"]
                        )
                        if not exists:
                            self.add_medication_request(
                                patient_id,
                                encounter_id,
                                medication,
                                status="active" if row.get("eventtype", "").lower() != "discharge" else "completed",
                            )
        return {"synthetic_patients": 2, "mimic_rows_read": imported_rows}

    @staticmethod
    def _vital(label: str, value: Any, unit: str, timestamp: str) -> Dict[str, Any]:
        return {
            "status": "final",
            "code": {"text": label},
            "valueString" if isinstance(value, str) else "valueQuantity": (
                value if isinstance(value, str) else {"value": value, "unit": unit}
            ),
            "effectiveDateTime": timestamp,
        }

    def handle_fhir_request(
        self,
        method: str,
        path: str,
        query: Optional[Mapping[str, Any]] = None,
        body: Optional[Mapping[str, Any]] = None,
        actor_id: Optional[str] = None,
    ) -> tuple[Dict[str, Any], int]:
        """FHIR-shaped in-process request handler used by Flask and direct callers."""
        query = query or {}
        body = body or {}
        parts = path.strip("/").split("/")
        if len(parts) == 3 and parts[:2] == ["fhir", "Patient"] and method == "GET":
            patient_id = parts[2]
            self.check_access(actor_id or "", patient_id, "READ")
            return self.get_patient(patient_id), 200
        if len(parts) == 2 and parts[0] == "fhir" and parts[1] in _RESOURCE_LISTS:
            resource_type = parts[1]
            subject = body.get("subject")
            patient_reference = (
                subject.get("reference", "")
                if isinstance(subject, Mapping)
                else ""
            )
            patient_id = str(
                query.get("patient")
                or body.get("patient_id")
                or (patient_reference.rsplit("/", 1)[-1] if patient_reference else "")
            )
            if method == "GET":
                self.check_access(actor_id or "", patient_id, "READ")
                return {
                    "resourceType": "Bundle",
                    "type": "searchset",
                    "entry": [
                        {"resource": resource}
                        for resource in self.list_resources(resource_type, patient_id)
                    ],
                }, 200
            if method == "POST" and resource_type in {"Encounter", "Observation", "DocumentReference"}:
                self.check_access(actor_id or "", patient_id, "WRITE")
                if resource_type == "Encounter":
                    created = self.start_encounter(
                        patient_id,
                        str(
                            body.get("id")
                            or body.get("encounter_id")
                            or f"ENC-{uuid.uuid4()}"
                        ),
                        str(body.get("visit_type") or "INPATIENT"),
                        str(body.get("ward") or "Cardiology-Ward-B"),
                    )
                else:
                    encounter_id = str(body.get("encounter_id") or "")
                    if not encounter_id:
                        raise ValueError("encounter_id is required for this resource.")
                    created = (
                        self.add_observation(patient_id, encounter_id, body)
                        if resource_type == "Observation"
                        else self.add_document_reference(patient_id, encounter_id, body)
                    )
                return created, 201
        raise KeyError("FHIR endpoint not found.")


def create_fhir_blueprint(store: MockSmartOnFHIRStore) -> Blueprint:
    blueprint = Blueprint("mock_smart_fhir", __name__)

    @blueprint.route("/fhir/Patient/<patient_id>", methods=["GET"])
    def get_patient_route(patient_id: str):
        return _route(store, "GET", f"/fhir/Patient/{patient_id}")

    for resource_type in _RESOURCE_LISTS:
        def make_route(kind: str):
            def resource_route():
                return _route(store, request.method, f"/fhir/{kind}")
            resource_route.__name__ = f"{kind.lower()}_route"
            return resource_route
        blueprint.add_url_rule(
            f"/fhir/{resource_type}",
            endpoint=f"{resource_type.lower()}_route",
            view_func=make_route(resource_type),
            methods=["GET", "POST"] if resource_type in {"Encounter", "Observation", "DocumentReference"} else ["GET"],
        )
    return blueprint


def _route(store: MockSmartOnFHIRStore, method: str, path: str):
    try:
        body = request.get_json(silent=True) or {}
        data, status = store.handle_fhir_request(
            method,
            path,
            query=request.args,
            body=body,
            actor_id=request.headers.get("X-Actor-ID"),
        )
        return jsonify(data), status
    except PermissionError as error:
        return jsonify({"error": str(error)}), 403
    except KeyError as error:
        return jsonify({"error": str(error)}), 404
    except ValueError as error:
        return jsonify({"error": str(error)}), 400


_DEFAULT_STORE: Optional[MockSmartOnFHIRStore] = None
_DEFAULT_STORE_LOCK = threading.Lock()


def get_default_fhir_store() -> MockSmartOnFHIRStore:
    global _DEFAULT_STORE
    with _DEFAULT_STORE_LOCK:
        if _DEFAULT_STORE is None:
            store = MockSmartOnFHIRStore()
            store.seed_default_data(limit=100)
            _DEFAULT_STORE = store
        return _DEFAULT_STORE
