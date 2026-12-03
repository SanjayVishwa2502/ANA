"""Backward-compatible Tier 4 agent imports backed by the new shift graph."""

import uuid
from typing import Any, Dict, Optional, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.checkpoint.memory import MemorySaver

from tier4_orchestration.langgraph_agent import (
    AgentShiftState,
    NursingShiftAgent,
    build_agent_graph as _build_agent_graph,
)
from tier4_orchestration.mcp_tool_server import ClinicalMCPToolServer
from tier4_orchestration.mock_fhir_server import (
    DEFAULT_NURSE_ID,
    get_default_fhir_store,
)
from .mcp_fhir_pipeline import _NoRAGResults

_LEGACY_CHECKPOINTER = MemorySaver()


class NurseAgentState(TypedDict, total=False):
    messages: list[BaseMessage]
    patient_id: str
    active_dart_note: Dict[str, Any]
    requires_approval: bool
    shift_session_id: str
    context_retrieval_summary: str


def build_agent_graph(checkpointer: Optional[Any] = None):
    """Preserve the previous graph factory while using the guarded MCP graph."""
    server = ClinicalMCPToolServer(
        get_default_fhir_store(),
        rag_engine=_NoRAGResults(),
    )
    return _build_agent_graph(checkpointer or MemorySaver(), tool_server=server)


def process_nurse_input(state: NurseAgentState) -> NurseAgentState:
    """Process one compatibility-state turn through the new stateful graph."""
    thread_id = state.get("shift_session_id") or f"legacy_{uuid.uuid4().hex}"
    graph = build_agent_graph(checkpointer=_LEGACY_CHECKPOINTER)
    result = graph.invoke(
        state,
        config={"configurable": {"thread_id": thread_id}},
    )
    return result


def run_stateful_test() -> None:
    agent = NursingShiftAgent(
        tool_server=ClinicalMCPToolServer(
            get_default_fhir_store(),
            rag_engine=_NoRAGResults(),
        )
    )
    thread_id = f"shift_{uuid.uuid4().hex[:8]}"
    first = agent.invoke(
        "What were the patient's vital signs and ECG findings?",
        thread_id=thread_id,
        patient_id="MRN48291",
        encounter_id="ENC-2026-002",
        nurse_id=DEFAULT_NURSE_ID,
    )
    second = agent.invoke(
        "Check medication safety for heparin bolus",
        thread_id=thread_id,
    )
    print(first["messages"][-1].content)
    print(second["messages"][-1].content)


__all__ = ["AgentShiftState", "NurseAgentState", "NursingShiftAgent", "build_agent_graph"]
