"""Backward-compatible LangChain facades over the audited Tier 4 MCP server."""

import json
from typing import Any, Dict

from langchain_core.tools import tool

from tier4_orchestration.mcp_tool_server import ClinicalMCPToolServer
from tier4_orchestration.mock_fhir_server import (
    DEFAULT_NURSE_ID,
    get_default_fhir_store,
)

_DEFAULT_STORE = get_default_fhir_store()
MOCK_FHIR_DB = {
    patient_id: _DEFAULT_STORE.get_patient(patient_id)
    for patient_id in ("MRN48291", "MRN48292")
}


class _NoRAGResults:
    """Keep the legacy tool interface lightweight while retaining FHIR history."""

    @staticmethod
    def retrieve_ranked_context(query: str, patient_id: str, top_k: int = 4) -> Dict[str, Any]:
        return {
            "query": query,
            "patient_id": patient_id,
            "top_k": top_k,
            "results": [],
        }


def _server() -> ClinicalMCPToolServer:
    return ClinicalMCPToolServer(_DEFAULT_STORE, rag_engine=_NoRAGResults())


@tool
def lookup_patient_history(patient_id: str) -> str:
    """Fetch patient-scoped longitudinal FHIR records through the RBAC boundary."""
    result = _server().call_tool(
        "lookup_patient_history",
        {"patient_id": patient_id, "query": "patient history", "top_k": 4},
        DEFAULT_NURSE_ID,
    )
    result.pop("_audit_event")
    return json.dumps(result["history"]["patient"], ensure_ascii=False)


@tool
def check_medication_interaction(medication: str) -> str:
    """Run an administrative formulary-reference comparison with active medications."""
    result = _server().call_tool(
        "check_medication_interaction",
        {"patient_id": "MRN48291", "proposed_drug": medication},
        DEFAULT_NURSE_ID,
    )
    result.pop("_audit_event")
    signals = result["interaction_signals"]
    if signals:
        detail = "; ".join(signal["message"] for signal in signals)
        return f"Verified administrative reference: {detail} {result['disclaimer']}"
    return f"Verified administrative reference: no configured interaction signal found. {result['disclaimer']}"


def run_mcp_tool_test() -> None:
    print("Initializing audited local MCP tools and Mock Smart-on-FHIR store...")
    print(lookup_patient_history.invoke({"patient_id": "MRN48291"}))
    print(check_medication_interaction.invoke({"medication": "Heparin"}))
