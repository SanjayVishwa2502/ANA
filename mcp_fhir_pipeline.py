"""Compatibility exports for the patient-scoped Tier 4 MCP tools."""

from tier4_agentic.mcp_fhir_pipeline import (
    check_medication_interaction,
    lookup_patient_history,
    run_mcp_tool_test,
)

__all__ = [
    "check_medication_interaction",
    "lookup_patient_history",
    "run_mcp_tool_test",
]


if __name__ == "__main__":
    run_mcp_tool_test()
