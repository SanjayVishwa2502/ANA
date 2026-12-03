"""Strict, audited JSON-RPC tool boundary for local clinical administration."""

import asyncio
import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional
import uuid

import httpx

from .mock_fhir_server import MockSmartOnFHIRStore
from tier5_security.ledger_engine import OffChainEncryptedVault

logger = logging.getLogger(__name__)
ADMINISTRATIVE_DISCLAIMER = (
    "Administrative formulary reference only. This assistant does not diagnose, "
    "prescribe, recommend treatment, or replace nurse/pharmacist verification."
)
_INTERACTION_RULES = (
    (("heparin",), ("aspirin", "nsaid"), "Major bleeding risk signal; verify with the approved formulary."),
    (("nitroglycerin",), ("sildenafil",), "Severe hypotension risk signal; verify with the approved formulary."),
    (("furosemide",), ("digoxin",), "Hypokalemia-related toxicity risk signal; verify with the approved formulary."),
)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


class ClinicalMCPToolServer:
    """Expose exactly three allow-listed tools with per-call RBAC and audit."""

    _tool_names = (
        "lookup_patient_history",
        "check_medication_interaction",
        "submit_flowsheet_entry",
    )

    def __init__(
        self,
        fhir_store: MockSmartOnFHIRStore,
        rag_engine: Any = None,
        *,
        fhir_app: Any = None,
        fhir_base_url: Optional[str] = None,
    ):
        self.fhir_store = fhir_store
        self.ledger = fhir_store.ledger
        self.vault = OffChainEncryptedVault(self.ledger.ledger_dir)
        self.rag_engine = rag_engine
        self.fhir_base_url = (
            fhir_base_url or os.environ.get("FHIR_BASE_URL") or ""
        ).rstrip("/")
        if fhir_app is None and not self.fhir_base_url:
            from .fhir_fastapi_server import create_fhir_app
            fhir_app = create_fhir_app(fhir_store)
        self.fhir_app = fhir_app

    def _request(
        self,
        method: str,
        path: str,
        actor_id: str,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        async def send():
            transport = (
                None
                if self.fhir_base_url
                else httpx.ASGITransport(app=self.fhir_app)
            )
            if self.fhir_base_url:
                base_url = self.fhir_base_url
                if not base_url.endswith("/fhir"):
                    base_url += "/fhir"
                base_url += "/"
            else:
                base_url = "http://fhir.local/fhir/"
            async with httpx.AsyncClient(
                transport=transport,
                base_url=base_url,
                timeout=10.0,
            ) as client:
                return await client.request(
                    method,
                    path.lstrip("/"),
                    headers={"X-Actor-Id": actor_id},
                    **kwargs,
                )

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            response = asyncio.run(send())
        else:
            raise RuntimeError(
                "Synchronous MCP calls cannot run inside an active asyncio event loop."
            )
        if response.status_code >= 400:
            detail = response.json()
            issue = (detail.get("issue") or [{}])[0]
            message = issue.get("diagnostics") or response.reason_phrase
            if response.status_code == 403:
                raise PermissionError(message)
            if response.status_code == 404:
                raise KeyError(message)
            if response.status_code in {400, 422}:
                raise ValueError(message)
            raise RuntimeError(f"FHIR HTTP {response.status_code}: {message}")
        return response.json()

    @staticmethod
    def _resources(bundle: Mapping[str, Any]) -> list[Dict[str, Any]]:
        return [
            entry["resource"]
            for entry in bundle.get("entry", [])
            if isinstance(entry, Mapping) and isinstance(entry.get("resource"), dict)
        ]

    def list_tools(self) -> list[Dict[str, Any]]:
        return [
            {
                "name": "lookup_patient_history",
                "description": "Retrieve patient-scoped longitudinal visit context.",
                "inputSchema": {
                    "type": "object",
                    "required": ["patient_id", "query"],
                    "properties": {
                        "patient_id": {"type": "string"},
                        "query": {"type": "string"},
                        "encounter_id": {"type": "string"},
                        "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
                    },
                },
            },
            {
                "name": "check_medication_interaction",
                "description": "Compare a proposed drug with active longitudinal medication records.",
                "inputSchema": {
                    "type": "object",
                    "required": ["patient_id", "proposed_drug"],
                    "properties": {
                        "patient_id": {"type": "string"},
                        "proposed_drug": {"type": "string"},
                    },
                },
            },
            {
                "name": "submit_flowsheet_entry",
                "description": "Commit nurse-approved vitals and a DART note to an active encounter.",
                "inputSchema": {
                    "type": "object",
                    "required": ["patient_id", "encounter_id", "approved_payload", "hitl_approved"],
                    "properties": {
                        "patient_id": {"type": "string"},
                        "encounter_id": {"type": "string"},
                        "approved_payload": {"type": "object"},
                        "hitl_approved": {"type": "boolean"},
                    },
                },
            },
        ]

    def call_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        actor_id: str,
    ) -> Dict[str, Any]:
        if not isinstance(arguments, Mapping):
            raise ValueError("arguments must be a JSON object.")
        patient_id = str(arguments.get("patient_id") or "")
        encounter_id = str(arguments.get("encounter_id") or "")
        status = "SUCCESS"
        response: Dict[str, Any] = {}
        try:
            if tool_name not in self._tool_names:
                status = "DENIED"
                logger.warning("Rejected unregistered MCP tool call: %s", tool_name)
                raise PermissionError(f"Tool {tool_name!r} is not allow-listed.")
            if not patient_id:
                raise ValueError("patient_id is required for every MCP tool call.")
            required_scope = (
                "WRITE" if tool_name == "submit_flowsheet_entry" else "READ"
            )
            if not self.ledger.check_access(actor_id, patient_id, required_scope):
                raise PermissionError(
                    f"Actor {actor_id!r} has no active {required_scope} grant "
                    f"for patient {patient_id!r}."
                )
            if tool_name == "lookup_patient_history":
                response = self._lookup_patient_history(arguments, actor_id)
            elif tool_name == "check_medication_interaction":
                response = self._check_medication_interaction(arguments, actor_id)
            else:
                response = self._submit_flowsheet_entry(arguments, actor_id)
            event = self._make_audit_event(
                actor_id, patient_id, encounter_id, tool_name, arguments, response, status
            )
            self._append_and_anchor_audit_event(event)
            return {**response, "_audit_event": event}
        except Exception as error:
            if isinstance(error, PermissionError):
                status = "DENIED"
                logger.warning("MCP access denied for tool %s and actor %s", tool_name, actor_id)
            else:
                status = "ERROR"
            self._append_and_anchor_audit_event(
                self._make_audit_event(
                    actor_id, patient_id, encounter_id, tool_name, arguments,
                    {"error": type(error).__name__}, status,
                )
            )
            raise

    def _append_and_anchor_audit_event(self, event: Mapping[str, Any]) -> None:
        self.fhir_store.append_audit_event(event)
        self.ledger.drain_mcp_audit_queue(self.fhir_store.audit_path)

    def _lookup_patient_history(
        self, arguments: Mapping[str, Any], actor_id: str
    ) -> Dict[str, Any]:
        patient_id = str(arguments["patient_id"])
        query = str(arguments["query"])
        top_k = arguments.get("top_k", 4)
        if not query.strip():
            raise ValueError("query must be a non-empty string.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 10:
            raise ValueError("top_k must be an integer from 1 to 10.")
        patient = self._request("GET", f"Patient/{patient_id}", actor_id)
        encounters = self._resources(
            self._request(
                "GET", "Encounter", actor_id, params={"patient": patient_id}
            )
        )
        observations = self._resources(
            self._request(
                "GET", "Observation", actor_id, params={"patient": patient_id}
            )
        )
        reports = self._resources(
            self._request(
                "GET", "DiagnosticReport", actor_id, params={"patient": patient_id}
            )
        )
        documents = self._resources(
            self._request(
                "GET", "DocumentReference", actor_id, params={"patient": patient_id}
            )
        )
        medications = self._resources(
            self._request(
                "GET", "MedicationRequest", actor_id, params={"patient": patient_id}
            )
        )
        summary = {
            "patient": patient,
            "encounters": encounters,
            "observations": observations,
            "diagnostic_reports": reports,
            "medications": medications,
            "active_medications": [
                item for item in medications if item.get("status") == "active"
            ],
            "historical_medications": [
                item for item in medications if item.get("status") != "active"
            ],
            "document_references": documents,
        }
        encounter_id = arguments.get("encounter_id")
        if encounter_id:
            ref = f"Encounter/{encounter_id}"
            summary["encounters"] = [r for r in summary["encounters"] if r["id"] == encounter_id]
            for key in ("observations", "diagnostic_reports", "medications", "document_references"):
                summary[key] = [
                    record for record in summary[key]
                    if record.get("encounter", {}).get("reference") == ref
                ]
        rag = self.rag_engine
        if rag is None:
            from tier3_rag.temporal_rag_engine import get_default_temporal_rag_engine
            rag = get_default_temporal_rag_engine()
        rag_result = rag.retrieve_ranked_context(query, patient_id, top_k=top_k)
        rag_results = rag_result.get("results", [])
        if encounter_id:
            rag_results = [
                item for item in rag_results
                if item.get("encounter_id")
                == encounter_id
                or (item.get("metadata") or {}).get("encounter_id")
                == encounter_id
            ]
        return {
            "patient_id": patient_id,
            "history": summary,
            "rag_results": rag_results,
            "encounter_filter": encounter_id,
        }

    def _check_medication_interaction(
        self, arguments: Mapping[str, Any], actor_id: str
    ) -> Dict[str, Any]:
        patient_id = str(arguments["patient_id"])
        proposed_drug = str(arguments["proposed_drug"]).strip()
        if not proposed_drug:
            raise ValueError("proposed_drug must be non-empty.")
        medications = self._resources(
            self._request(
                "GET",
                "MedicationRequest",
                actor_id,
                params={"patient": patient_id},
            )
        )
        active = [
            resource for resource in medications
            if str(resource.get("status", "")).lower() == "active"
        ]
        names = [
            str(resource.get("medicationCodeableConcept", {}).get("text", ""))
            for resource in active
        ]
        interactions = []
        combined = " ".join([proposed_drug, *names]).lower()
        for left_terms, right_terms, message in _INTERACTION_RULES:
            if any(term in combined for term in left_terms) and any(
                term in combined for term in right_terms
            ):
                interactions.append(
                    {"severity": "MAJOR", "message": message, "reference": "Administrative Formulary"}
                )
        return {
            "patient_id": patient_id,
            "proposed_drug": proposed_drug,
            "active_medications": names,
            "interaction_signals": interactions,
            "disclaimer": ADMINISTRATIVE_DISCLAIMER,
        }

    def _submit_flowsheet_entry(
        self, arguments: Mapping[str, Any], actor_id: str
    ) -> Dict[str, Any]:
        patient_id = str(arguments["patient_id"])
        encounter_id = str(arguments["encounter_id"])
        payload = arguments["approved_payload"]
        if not isinstance(payload, Mapping):
            raise ValueError("approved_payload must be an object.")
        if arguments.get("hitl_approved") is not True:
            raise PermissionError("Explicit HITL approval is required before flowsheet submission.")
        if payload.get("requires_manual_flag", True) and arguments.get("hitl_approved") is not True:
            raise PermissionError("The manual-review gate is not approved.")
        timestamp = _utc_now()
        vitals = payload.get("flowsheet_vitals") or {}
        if not isinstance(vitals, Mapping):
            raise ValueError("flowsheet_vitals must be an object.")
        observations = []
        units = {
            "heart_rate_bpm": ("8867-4", "Heart rate", "/min"),
            "bp_systolic_mmhg": ("8480-6", "Systolic blood pressure", "mm[Hg]"),
            "bp_diastolic_mmhg": ("8462-4", "Diastolic blood pressure", "mm[Hg]"),
            "spo2_percent": ("2708-6", "Oxygen saturation", "%"),
            "respiratory_rate_bpm": ("9279-1", "Respiratory rate", "/min"),
            "temperature_celsius": ("8310-5", "Body temperature", "Cel"),
        }
        for field, raw_value in vitals.items():
            value = raw_value.get("value") if isinstance(raw_value, Mapping) else raw_value
            if value is None or field not in units:
                continue
            code, label, unit = units[field]
            observations.append(
                self._request(
                    "POST",
                    "Observation",
                    actor_id,
                    json={
                        "resourceType": "Observation",
                        "status": "final",
                        "code": {
                            "coding": [{
                                "system": "http://loinc.org",
                                "code": code,
                                "display": label,
                            }],
                            "text": label,
                        },
                        "subject": {"reference": f"Patient/{patient_id}"},
                        "encounter": {"reference": f"Encounter/{encounter_id}"},
                        "effectiveDateTime": timestamp,
                        "valueQuantity": {
                            "value": value,
                            "unit": unit,
                            "system": "http://unitsofmeasure.org",
                            "code": unit,
                        },
                    },
                )
            )
        encrypted_payload = self.vault.encrypt_payload(payload)
        document = self._request(
            "POST",
            "DocumentReference",
            actor_id,
            json={
                "resourceType": "DocumentReference",
                "status": "current",
                "type": {"text": "Nurse-approved DART note"},
                "subject": {"reference": f"Patient/{patient_id}"},
                "encounter": {"reference": f"Encounter/{encounter_id}"},
                "date": timestamp,
                "author": [{"reference": f"Practitioner/{actor_id}"}],
                "hitl_approved": True,
                "meta": {
                    "tag": [{
                        "system": "urn:ana:hitl",
                        "code": "approved",
                        "display": "Nurse approved",
                    }]
                },
                "content": [
                    {
                        "attachment": {
                            "contentType": "application/vnd.ana.dart+aes256gcm",
                            "data": encrypted_payload,
                            "title": "Encrypted approved Nursing DART Note",
                        }
                    }
                ],
            },
        )
        return {
            "patient_id": patient_id,
            "encounter_id": encounter_id,
            "observations": observations,
            "document_reference": document,
        }

    @staticmethod
    def _make_audit_event(
        actor_id: str,
        patient_id: str,
        encounter_id: str,
        tool_name: str,
        arguments: Mapping[str, Any],
        response: Mapping[str, Any],
        status: str,
    ) -> Dict[str, Any]:
        arguments_hash = _digest(arguments)
        response_hash = _digest(response)
        event_type = {
            "lookup_patient_history": "PATIENT_HISTORY_ACCESSED",
            "check_medication_interaction": "MED_CHECK_EXECUTED",
            "submit_flowsheet_entry": "FLOWSHEET_WRITTEN",
        }.get(tool_name, "UNAUTHORIZED_TOOL_CALL")
        if status == "DENIED" and tool_name in ClinicalMCPToolServer._tool_names:
            event_type = "ACCESS_DENIED"
        return {
            "event_id": str(uuid.uuid4()),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "actor_id": actor_id,
            "patient_id": patient_id,
            "encounter_id": encounter_id,
            "tool_name": tool_name,
            "event_type": event_type,
            "arguments_sha256": arguments_hash,
            "response_sha256": response_hash,
            "payload_sha256": hashlib.sha256(
                f"{arguments_hash}:{response_hash}".encode("ascii")
            ).hexdigest(),
            "status": status,
        }

    def handle_jsonrpc(self, request_dict: Mapping[str, Any]) -> Dict[str, Any]:
        request_id = request_dict.get("id")
        if request_dict.get("jsonrpc") != "2.0" or not isinstance(request_dict.get("method"), str):
            return self._rpc_error(request_id, -32600, "Invalid Request")
        method = request_dict["method"]
        params = request_dict.get("params") or {}
        if not isinstance(params, Mapping):
            return self._rpc_error(request_id, -32602, "Invalid params")
        if method in {"tools/list", "list_tools"}:
            return {"jsonrpc": "2.0", "id": request_id, "result": {"tools": self.list_tools()}}
        if method not in {"tools/call", "call_tool"}:
            logger.warning("Rejected unknown JSON-RPC MCP method: %s", method)
            return self._rpc_error(request_id, -32601, "Method not found")
        name = params.get("name") or params.get("tool_name")
        arguments = params.get("arguments") or {}
        actor_id = params.get("actor_id")
        if not isinstance(name, str) or not isinstance(arguments, Mapping) or not isinstance(actor_id, str):
            return self._rpc_error(request_id, -32602, "Invalid params")
        try:
            result = self.call_tool(name, arguments, actor_id)
        except PermissionError as error:
            return self._rpc_error(request_id, -32601 if name not in self._tool_names else -32001, str(error))
        except (ValueError, KeyError) as error:
            return self._rpc_error(request_id, -32602, str(error))
        event = result.pop("_audit_event")
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                "isError": False,
                "audit_event": event,
            },
        }

    @staticmethod
    def _rpc_error(request_id: Any, code: int, message: str) -> Dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": code, "message": message},
        }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
