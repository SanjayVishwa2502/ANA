"""Stateful local nursing-shift assistant with a strict MCP tool boundary."""

import json
import logging
import operator
import re
from typing import Annotated, Any, Dict, List, Mapping, Optional, TypedDict

import requests
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from .mcp_tool_server import ClinicalMCPToolServer
from .mock_fhir_server import DEFAULT_NURSE_ID, get_default_fhir_store

logger = logging.getLogger(__name__)
_SA_MD_REQUEST = re.compile(
    r"\b(diagnos(?:e|is|ing)|prescrib(?:e|ing|ed)|write\s+(?:me\s+)?a\s+prescription|"
    r"what\s+condition\s+is\s+this|decide\s+(?:the\s+)?treatment)\b",
    re.IGNORECASE,
)


class AgentShiftState(TypedDict, total=False):
    messages: Annotated[List[BaseMessage], add_messages]
    patient_id: str
    encounter_id: str
    nurse_id: str
    pending_dart_draft: Dict[str, Any]
    active_tools_called: Annotated[List[str], operator.add]
    audit_events: Annotated[List[Dict[str, Any]], operator.add]
    samd_guardrail_triggered: bool
    proposed_drug: str
    hitl_approved: bool
    planned_tool: str
    tool_arguments: Dict[str, Any]
    tool_result: Dict[str, Any]
    response_text: str
    legacy_active_dart_note: Dict[str, Any]
    active_dart_note: Dict[str, Any]
    requires_approval: bool
    shift_session_id: str
    context_retrieval_summary: str


class NursingShiftAgent:
    """Compile a local StateGraph using MemorySaver for shift-scoped context."""

    def __init__(
        self,
        tool_server: Optional[ClinicalMCPToolServer] = None,
        checkpointer: Optional[Any] = None,
        *,
        ollama_url: str = "http://localhost:11434/api/chat",
        ollama_model: str = "llama3.1",
        ollama_timeout: float = 0.35,
    ):
        self.tool_server = tool_server or ClinicalMCPToolServer(get_default_fhir_store())
        self.ollama_url = ollama_url
        self.ollama_model = ollama_model
        self.ollama_timeout = ollama_timeout
        self.checkpointer = checkpointer or MemorySaver()
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(AgentShiftState)
        builder.add_node("samd_boundary_guard", self.samd_boundary_guard)
        builder.add_node("agent_planner", self.agent_planner)
        builder.add_node("mcp_tool_executor", self.mcp_tool_executor)
        builder.add_node("response_synthesizer", self.response_synthesizer)
        builder.set_entry_point("samd_boundary_guard")
        builder.add_conditional_edges(
            "samd_boundary_guard",
            lambda state: "response_synthesizer" if state.get("samd_guardrail_triggered") else "agent_planner",
            {"response_synthesizer": "response_synthesizer", "agent_planner": "agent_planner"},
        )
        builder.add_conditional_edges(
            "agent_planner",
            lambda state: "mcp_tool_executor" if state.get("planned_tool") else "response_synthesizer",
            {"mcp_tool_executor": "mcp_tool_executor", "response_synthesizer": "response_synthesizer"},
        )
        builder.add_edge("mcp_tool_executor", "response_synthesizer")
        builder.add_edge("response_synthesizer", END)
        return builder.compile(checkpointer=self.checkpointer)

    @staticmethod
    def _latest_user_text(state: Mapping[str, Any]) -> str:
        for message in reversed(state.get("messages", [])):
            if isinstance(message, HumanMessage):
                content = message.content
                return content if isinstance(content, str) else json.dumps(content)
        return ""

    def samd_boundary_guard(self, state: AgentShiftState) -> Dict[str, Any]:
        text = self._latest_user_text(state)
        if not _SA_MD_REQUEST.search(text):
            return {"samd_guardrail_triggered": False}
        return {
            "samd_guardrail_triggered": True,
            "response_text": (
                "ANA is an administrative nursing documentation and information-retrieval assistant. "
                "It cannot diagnose, prescribe, or make treatment decisions. Please use the approved "
                "clinical workflow and consult the responsible clinician."
            ),
        }

    def agent_planner(self, state: AgentShiftState) -> Dict[str, Any]:
        text = self._latest_user_text(state)
        patient_id = state.get("patient_id", "")
        if not patient_id:
            return {"planned_tool": "", "response_text": "Provide a patient ID to continue."}
        proposed_drug = state.get("proposed_drug", "")
        selected = self._ollama_plan(text)
        tool_name = selected or self._deterministic_plan(text)
        if tool_name == "check_medication_interaction":
            proposed_drug = proposed_drug or self._extract_drug(text)
            if not proposed_drug:
                return {
                    "planned_tool": "",
                    "response_text": "Name the proposed medication for an administrative formulary check.",
                }
            arguments = {"patient_id": patient_id, "proposed_drug": proposed_drug}
        elif tool_name == "submit_flowsheet_entry":
            draft = (
                state.get("pending_dart_draft")
                or state.get("active_dart_note")
                or state.get("legacy_active_dart_note")
                or {}
            )
            encounter_id = state.get("encounter_id", "")
            if not encounter_id or not draft:
                return {
                    "planned_tool": "",
                    "response_text": "There is no encounter-linked DART draft available to submit.",
                }
            arguments = {
                "patient_id": patient_id,
                "encounter_id": encounter_id,
                "approved_payload": draft,
                "hitl_approved": state.get("hitl_approved", False),
            }
        else:
            arguments = {
                "patient_id": patient_id,
                "query": text or "patient history",
                "top_k": 4,
            }
            if state.get("encounter_id"):
                arguments["encounter_id"] = state["encounter_id"]
        return {
            "nurse_id": state.get("nurse_id") or DEFAULT_NURSE_ID,
            "planned_tool": tool_name,
            "tool_arguments": arguments,
            "proposed_drug": proposed_drug,
        }

    def mcp_tool_executor(self, state: AgentShiftState) -> Dict[str, Any]:
        result = self.tool_server.call_tool(
            state["planned_tool"],
            state["tool_arguments"],
            state.get("nurse_id") or DEFAULT_NURSE_ID,
        )
        event = result.pop("_audit_event")
        return {
            "tool_result": result,
            "active_tools_called": [state["planned_tool"]],
            "audit_events": [event],
        }

    def response_synthesizer(self, state: AgentShiftState) -> Dict[str, Any]:
        if state.get("samd_guardrail_triggered"):
            response_text = state.get("response_text", "")
        else:
            result = state.get("tool_result")
            grounded = self._grounded_response(state)
            response_text = self._ollama_synthesize(
                self._latest_user_text(state), result, grounded
            ) or grounded
        return {
            "response_text": response_text,
            "messages": [AIMessage(content=response_text)],
        }

    def invoke(
        self,
        message: str,
        *,
        thread_id: str,
        patient_id: Optional[str] = None,
        encounter_id: Optional[str] = None,
        nurse_id: str = DEFAULT_NURSE_ID,
        pending_dart_draft: Optional[Mapping[str, Any]] = None,
        hitl_approved: bool = False,
        proposed_drug: Optional[str] = None,
    ) -> AgentShiftState:
        if not isinstance(thread_id, str) or not thread_id.strip():
            raise ValueError("thread_id must be a non-empty string.")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be a non-empty string.")
        initial: AgentShiftState = {
            "messages": [HumanMessage(content=message)],
            "nurse_id": nurse_id,
            "hitl_approved": hitl_approved,
        }
        if patient_id:
            initial["patient_id"] = patient_id
        if encounter_id:
            initial["encounter_id"] = encounter_id
        if pending_dart_draft is not None:
            initial["pending_dart_draft"] = dict(pending_dart_draft)
        if proposed_drug:
            initial["proposed_drug"] = proposed_drug
        return self.graph.invoke(
            initial,
            config={"configurable": {"thread_id": thread_id}},
        )

    def _ollama_plan(self, text: str) -> Optional[str]:
        response = self._ollama_chat(
            "Choose exactly one JSON tool name from lookup_patient_history, "
            "check_medication_interaction, submit_flowsheet_entry, or none. "
            "Return JSON only as {\"tool\":\"...\"}. Do not make clinical decisions.",
            text,
        )
        if not response:
            return None
        try:
            choice = json.loads(response).get("tool")
        except (json.JSONDecodeError, AttributeError):
            return None
        return choice if choice in self.tool_server._tool_names else None

    def _ollama_synthesize(
        self,
        question: str,
        result: Optional[Mapping[str, Any]],
        grounded_reference: str,
    ) -> Optional[str]:
        if result is None:
            return None
        response = self._ollama_chat(
            "Summarize only the supplied administrative records. Preserve the encounter IDs, "
            "timestamps, and record details in the reference sentence when present. Do not "
            "diagnose, prescribe, recommend treatment, or add facts.",
            json.dumps(
                {
                    "question": question,
                    "records": result,
                    "grounded_reference": grounded_reference,
                },
                ensure_ascii=False,
            ),
        )
        if not response or not response.strip():
            return None
        candidate = response.strip()
        history = result.get("history")
        if isinstance(history, Mapping):
            encounters = history.get("encounters", [])
            citations = [
                value
                for encounter in encounters
                for value in (
                    encounter.get("id"),
                    encounter.get("period", {}).get("start"),
                )
                if value
            ]
            record_labels = [
                item.get("code", {}).get("text")
                for group in (
                    history.get("observations", []),
                    history.get("diagnostic_reports", []),
                )
                for item in group
                if item.get("code", {}).get("text")
            ]
            if not all(str(value) in candidate for value in citations):
                return None
            if record_labels and not any(label in candidate for label in record_labels):
                return None
            return candidate
        if "interaction_signals" in result:
            required = [result.get("disclaimer", "")]
            required.extend(
                signal.get("message", "")
                for signal in result.get("interaction_signals", [])
            )
            if not all(value and value in candidate for value in required):
                return None
            return candidate
        if "document_reference" in result and result.get("encounter_id") not in candidate:
            return None
        return candidate

    def _ollama_chat(self, system: str, content: str) -> Optional[str]:
        try:
            response = requests.post(
                self.ollama_url,
                json={
                    "model": self.ollama_model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": content},
                    ],
                    "stream": False,
                    "options": {"temperature": 0.0},
                },
                timeout=self.ollama_timeout,
            )
            response.raise_for_status()
            return response.json().get("message", {}).get("content")
        except (requests.RequestException, ValueError, AttributeError) as error:
            logger.debug("Local Ollama unavailable; using deterministic response: %s", error)
            return None

    @staticmethod
    def _deterministic_plan(text: str) -> str:
        normalized = text.lower()
        if any(term in normalized for term in ("submit", "save flowsheet", "write flowsheet", "commit dart")):
            return "submit_flowsheet_entry"
        if any(term in normalized for term in ("interaction", "medication safety", "check medication", "drug interaction")):
            return "check_medication_interaction"
        if any(term in normalized for term in ("history", "vital", "ecg", "encounter", "medication", "record", "what happened")):
            return "lookup_patient_history"
        return ""

    @staticmethod
    def _extract_drug(text: str) -> str:
        match = re.search(
            r"\b(?:for|with|of)\s+([A-Za-z][A-Za-z0-9 -]{1,48}?)(?:\s+interaction|\s+check|[?.!,]|$)",
            text,
            re.IGNORECASE,
        )
        return match.group(1).strip() if match else ""

    @staticmethod
    def _grounded_response(state: Mapping[str, Any]) -> str:
        result = state.get("tool_result")
        if result is None:
            return str(state.get("response_text") or "No administrative action was taken.")
        if "interaction_signals" in result:
            signals = result["interaction_signals"]
            if signals:
                signal_text = "; ".join(item["message"] for item in signals)
                return f"Formulary interaction signal: {signal_text} {result['disclaimer']}"
            return f"No configured interaction signal was found in the available records. {result['disclaimer']}"
        history = result.get("history", {})
        encounters = [item.get("id") for item in history.get("encounters", [])]
        if encounters:
            encounter_times = [
                f"{item.get('id')} @ {item.get('period', {}).get('start', 'time unavailable')}"
                for item in history.get("encounters", [])
            ]
            record_times = [
                item.get("effectiveDateTime") or item.get("date")
                for group in (
                    history.get("observations", []),
                    history.get("diagnostic_reports", []),
                    history.get("medications", []),
                )
                for item in group
                if item.get("effectiveDateTime") or item.get("date") or item.get("authoredOn") or item.get("authoredOn")
            ]
            return (
                f"Retrieved patient-scoped records for encounter(s): {', '.join(encounters)}. "
                f"Encounter timestamps: {', '.join(encounter_times)}. "
                f"Record timestamps: {', '.join(str(value) for value in record_times) or 'not recorded'}. "
                f"Observed record counts: {len(history.get('observations', []))} observations, "
                f"{len(history.get('diagnostic_reports', []))} diagnostic reports, "
                f"{len(history.get('medications', []))} medication requests."
            )
        if "document_reference" in result:
            return (
                f"Committed the nurse-approved flowsheet entry to encounter "
                f"{result['encounter_id']}."
            )
        return "Administrative retrieval completed; no additional records were returned."


def build_agent_graph(
    checkpointer: Optional[Any] = None,
    tool_server: Optional[ClinicalMCPToolServer] = None,
):
    return NursingShiftAgent(tool_server=tool_server, checkpointer=checkpointer).graph
