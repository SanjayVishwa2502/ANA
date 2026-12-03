"""FastAPI Mock Smart-on-FHIR R4 server backed by the shared JSON store."""

import re
from datetime import datetime, timezone
from typing import Any, Dict, Literal, Mapping, Optional

from fastapi import FastAPI, Header, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, model_validator

from .mock_fhir_server import MockSmartOnFHIRStore, get_default_fhir_store

_LOINC = {
    "heart rate": ("8867-4", "Heart rate", "/min"),
    "heart_rate_bpm": ("8867-4", "Heart rate", "/min"),
    "systolic blood pressure": ("8480-6", "Systolic blood pressure", "mm[Hg]"),
    "bp_systolic_mmhg": ("8480-6", "Systolic blood pressure", "mm[Hg]"),
    "diastolic blood pressure": ("8462-4", "Diastolic blood pressure", "mm[Hg]"),
    "bp_diastolic_mmhg": ("8462-4", "Diastolic blood pressure", "mm[Hg]"),
    "oxygen saturation": ("2708-6", "Oxygen saturation", "%"),
    "spo2_percent": ("2708-6", "Oxygen saturation", "%"),
}
_BP_VALUE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*$")


class ObservationPayload(BaseModel):
    model_config = ConfigDict(extra="allow")

    resourceType: Literal["Observation"]
    status: Literal[
        "registered", "preliminary", "final", "amended", "corrected",
        "cancelled", "entered-in-error", "unknown",
    ]
    code: Dict[str, Any]
    subject: Dict[str, Any]
    encounter: Dict[str, Any]
    effectiveDateTime: Optional[str] = None
    valueQuantity: Optional[Dict[str, Any]] = None
    valueString: Optional[str] = None

    @model_validator(mode="after")
    def require_value(self):
        if self.valueQuantity is None and self.valueString is None:
            raise ValueError("Observation requires valueQuantity or valueString.")
        return self


class AttachmentPayload(BaseModel):
    model_config = ConfigDict(extra="allow")

    contentType: str
    data: Optional[str] = None
    url: Optional[str] = None
    title: Optional[str] = None

    @model_validator(mode="after")
    def require_data_or_url(self):
        if not self.data and not self.url:
            raise ValueError("Attachment requires data or url.")
        return self


class DocumentContentPayload(BaseModel):
    model_config = ConfigDict(extra="allow")

    attachment: AttachmentPayload


class DocumentReferencePayload(BaseModel):
    model_config = ConfigDict(extra="allow")

    resourceType: Literal["DocumentReference"]
    status: Literal["current", "superseded", "entered-in-error"]
    type: Dict[str, Any]
    subject: Dict[str, Any]
    encounter: Dict[str, Any]
    content: list[DocumentContentPayload]
    date: Optional[str] = None
    author: Optional[list[Dict[str, Any]]] = None
    meta: Optional[Dict[str, Any]] = None
    hitl_approved: Optional[bool] = None


def _outcome(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={
            "resourceType": "OperationOutcome",
            "issue": [{"severity": "error", "code": code, "diagnostics": message}],
        },
    )


def _patient_id(reference: Any) -> Optional[str]:
    if not isinstance(reference, str) or not reference.startswith("Patient/"):
        return None
    value = reference.removeprefix("Patient/")
    return value if value and "/" not in value else None


def _encounter_id(resource: Mapping[str, Any]) -> Optional[str]:
    reference = resource.get("encounter", {}).get("reference")
    if not isinstance(reference, str) or not reference.startswith("Encounter/"):
        return None
    return reference.removeprefix("Encounter/")


def _authorized(
    store: MockSmartOnFHIRStore, actor_id: Optional[str], patient_id: str, scope: str
) -> Optional[JSONResponse]:
    if not actor_id:
        return _outcome(403, "forbidden", "X-Actor-Id is required.")
    try:
        store.check_access(actor_id, patient_id, scope)
    except PermissionError:
        return _outcome(403, "forbidden", "The actor has no active grant for this patient.")
    return None


def _coding(code: str, display: str) -> Dict[str, Any]:
    return {
        "system": "http://loinc.org",
        "code": code,
        "display": display,
    }


def _normalize_observation(resource: Mapping[str, Any], patient_id: str) -> Dict[str, Any]:
    observation = dict(resource)
    text = str(observation.get("code", {}).get("text", "")).strip()
    loinc = _LOINC.get(text.lower())
    if loinc:
        code, display, unit = loinc
        quantity = observation.get("valueQuantity")
        if isinstance(quantity, Mapping):
            quantity = dict(quantity)
            quantity.setdefault("unit", unit)
            quantity.setdefault("system", "http://unitsofmeasure.org")
            quantity.setdefault("code", unit)
            observation["valueQuantity"] = quantity
        observation["code"] = {
            "coding": [_coding(code, display)],
            "text": display,
        }
    observation["resourceType"] = "Observation"
    observation["subject"] = {"reference": f"Patient/{patient_id}"}
    observation.setdefault("effectiveDateTime", datetime.now(timezone.utc).isoformat())
    return observation


def _observation_bundle(store: MockSmartOnFHIRStore, patient_id: str) -> Dict[str, Any]:
    entries = []
    for raw in store.list_resources("Observation", patient_id):
        code_text = str(raw.get("code", {}).get("text", "")).strip()
        text_value = raw.get("valueString")
        blood_pressure = _BP_VALUE.fullmatch(str(text_value)) if code_text.lower() == "blood pressure" else None
        if blood_pressure:
            for suffix, label, value in (
                ("systolic", "Systolic blood pressure", float(blood_pressure.group(1))),
                ("diastolic", "Diastolic blood pressure", float(blood_pressure.group(2))),
            ):
                code, display, unit = _LOINC[label.lower()]
                record = {
                    **raw,
                    "id": f"{raw['id']}-{suffix}",
                    "code": {"coding": [_coding(code, display)], "text": display},
                    "valueQuantity": {
                        "value": value,
                        "unit": unit,
                        "system": "http://unitsofmeasure.org",
                        "code": unit,
                    },
                }
                record.pop("valueString", None)
                entries.append(_normalize_observation(record, patient_id))
            continue
        entries.append(_normalize_observation(raw, patient_id))
    return {
        "resourceType": "Bundle",
        "type": "searchset",
        "total": len(entries),
        "entry": [{"resource": item} for item in entries],
    }


def _bundle(resources: list[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "resourceType": "Bundle",
        "type": "searchset",
        "total": len(resources),
        "entry": [{"resource": item} for item in resources],
    }


def create_fhir_app(store: MockSmartOnFHIRStore) -> FastAPI:
    app = FastAPI(title="ANA Mock Smart-on-FHIR R4 Server", version="4.0.1")

    @app.get("/fhir/.well-known/smart-configuration")
    def smart_configuration():
        return {
            "authorization_endpoint": "http://127.0.0.1:8001/auth/authorize",
            "token_endpoint": "http://127.0.0.1:8001/auth/token",
            "capabilities": [
                "launch-standalone",
                "context-standalone-patient",
                "permission-patient",
                "permission-user",
            ],
            "scopes_supported": [
                "patient/Patient.read",
                "patient/Observation.rs",
                "patient/DocumentReference.rs",
            ],
        }

    @app.get("/fhir/metadata")
    def metadata():
        return {
            "resourceType": "CapabilityStatement",
            "status": "active",
            "kind": "instance",
            "fhirVersion": "4.0.1",
            "format": ["json"],
            "rest": [{
                "mode": "server",
                "resource": [
                    {"type": resource, "interaction": [{"code": "read"}, {"code": "search-type"}]}
                    for resource in (
                        "Patient",
                        "Encounter",
                        "Observation",
                        "DiagnosticReport",
                        "DocumentReference",
                        "MedicationRequest",
                    )
                ],
            }],
        }

    @app.get("/fhir/Patient/{patient_id}")
    def get_patient(patient_id: str, actor_id: Optional[str] = Header(None, alias="X-Actor-Id")):
        try:
            stored = store.get_patient(patient_id)
        except KeyError:
            return _outcome(404, "not-found", f"Patient {patient_id!r} was not found.")
        denied = _authorized(store, actor_id, patient_id, "READ")
        if denied:
            return denied
        return {
            "resourceType": "Patient",
            "id": patient_id,
            "identifier": [{"system": "urn:ana:mrn", "value": patient_id}],
            "name": stored.get("name", []),
            "active": True,
        }

    @app.get("/fhir/Patient")
    def search_patients(actor_id: Optional[str] = Header(None, alias="X-Actor-Id")):
        if not actor_id:
            return _outcome(403, "forbidden", "X-Actor-Id is required.")
        resources = []
        for patient_id in store.list_patient_ids():
            try:
                store.check_access(actor_id, patient_id, "READ")
            except PermissionError:
                continue
            patient = store.get_patient(patient_id)
            resources.append({
                "resourceType": "Patient",
                "id": patient_id,
                "identifier": [{"system": "urn:ana:mrn", "value": patient_id}],
                "name": patient.get("name", []),
                "active": True,
            })
        return _bundle(resources)

    @app.get("/fhir/Encounter")
    def search_encounters(
        patient: str,
        actor_id: Optional[str] = Header(None, alias="X-Actor-Id"),
    ):
        denied = _authorized(store, actor_id, patient, "READ")
        if denied:
            return denied
        resources = []
        for item in store.list_resources("Encounter", patient):
            record = dict(item)
            record["status"] = (
                "finished" if item.get("status") == "DISCHARGED" else "in-progress"
            )
            record["subject"] = {"reference": f"Patient/{patient}"}
            resources.append(record)
        return _bundle(resources)

    @app.get("/fhir/Observation")
    def search_observations(
        patient: str,
        actor_id: Optional[str] = Header(None, alias="X-Actor-Id"),
    ):
        denied = _authorized(store, actor_id, patient, "READ")
        return denied or _observation_bundle(store, patient)

    @app.post("/fhir/Observation", status_code=201)
    def create_observation(
        payload: ObservationPayload,
        response: Response,
        actor_id: Optional[str] = Header(None, alias="X-Actor-Id"),
    ):
        patient_id = _patient_id(payload.subject.get("reference"))
        encounter_id = _encounter_id(payload.model_dump())
        if not patient_id or not encounter_id:
            return _outcome(400, "invalid", "Patient and Encounter references are required.")
        denied = _authorized(store, actor_id, patient_id, "WRITE")
        if denied:
            return denied
        try:
            stored = store.add_observation(
                patient_id, encounter_id, _normalize_observation(
                    payload.model_dump(exclude_none=True), patient_id
                )
            )
        except KeyError:
            return _outcome(404, "not-found", "Patient or encounter was not found.")
        except PermissionError:
            return _outcome(403, "forbidden", "Writes to discharged encounters are blocked.")
        response.headers["Location"] = f"/fhir/Observation/{stored['id']}"
        return stored

    @app.get("/fhir/DocumentReference")
    def search_documents(
        patient: str,
        actor_id: Optional[str] = Header(None, alias="X-Actor-Id"),
    ):
        denied = _authorized(store, actor_id, patient, "READ")
        if denied:
            return denied
        resources = []
        for item in store.list_resources("DocumentReference", patient):
            record = dict(item)
            record["resourceType"] = "DocumentReference"
            record["status"] = "current"
            record["subject"] = {"reference": f"Patient/{patient}"}
            record.setdefault("date", datetime.now(timezone.utc).isoformat())
            record.setdefault("type", {"text": "Nurse-approved DART note"})
            record.setdefault("author", [{"reference": f"Practitioner/{actor_id}"}])
            record.setdefault("content", [])
            for content in record["content"]:
                attachment = content.setdefault("attachment", {})
                attachment.setdefault("contentType", "application/json")
                attachment.setdefault("title", "Approved Nursing DART Note")
            resources.append(record)
        return _bundle(resources)

    @app.get("/fhir/DiagnosticReport")
    def search_diagnostic_reports(
        patient: str,
        actor_id: Optional[str] = Header(None, alias="X-Actor-Id"),
    ):
        denied = _authorized(store, actor_id, patient, "READ")
        if denied:
            return denied
        reports = [
            {**report, "subject": {"reference": f"Patient/{patient}"}}
            for report in store.list_resources("DiagnosticReport", patient)
        ]
        return _bundle(reports)

    @app.post("/fhir/DocumentReference", status_code=201)
    def create_document(
        payload: DocumentReferencePayload,
        response: Response,
        actor_id: Optional[str] = Header(None, alias="X-Actor-Id"),
    ):
        patient_id = _patient_id(payload.subject.get("reference"))
        encounter_id = _encounter_id(payload.model_dump())
        tags = (payload.meta or {}).get("tag") or []
        approved_tag = any(
            isinstance(tag, Mapping) and str(tag.get("code", "")).lower() in {"approved", "hitl-approved"}
            for tag in tags
        )
        if payload.hitl_approved is not True and not approved_tag:
            return _outcome(403, "forbidden", "Explicit HITL approval is required.")
        if not payload.content:
            return _outcome(400, "invalid", "DocumentReference content requires an attachment.")
        if not patient_id or not encounter_id:
            return _outcome(400, "invalid", "Patient and Encounter references are required.")
        denied = _authorized(store, actor_id, patient_id, "WRITE")
        if denied:
            return denied
        try:
            resource = payload.model_dump(exclude_none=True, exclude={"hitl_approved"})
            stored = store.add_document_reference(patient_id, encounter_id, resource)
        except KeyError:
            return _outcome(404, "not-found", "Patient or encounter was not found.")
        except PermissionError:
            return _outcome(403, "forbidden", "Writes to discharged encounters are blocked.")
        response.headers["Location"] = f"/fhir/DocumentReference/{stored['id']}"
        return stored

    @app.get("/fhir/MedicationRequest")
    def search_medications(
        patient: str,
        actor_id: Optional[str] = Header(None, alias="X-Actor-Id"),
    ):
        denied = _authorized(store, actor_id, patient, "READ")
        return denied or _bundle(store.list_resources("MedicationRequest", patient))

    return app


app = create_fhir_app(get_default_fhir_store())


def start_server(host: str = "127.0.0.1", port: int = 8001) -> None:
    import uvicorn

    print(f"ANA Mock Smart-on-FHIR R4 docs: http://{host}:{port}/docs")
    print(f"Patient example: http://{host}:{port}/fhir/Patient/MRN48291")
    uvicorn.run(app, host=host, port=port)
