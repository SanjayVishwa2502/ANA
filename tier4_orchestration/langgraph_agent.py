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
_NO_INFORMATION_ANSWER = "No information available."
_HISTORY_QUERY_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "before", "but",
    "by", "can", "did", "do", "does", "for", "from", "had", "has", "have",
    "how", "in", "is", "it", "last", "latest", "me", "most", "my", "newest",
    "of", "on", "or", "our", "patient", "patients", "please", "recent",
    "show", "tell", "the", "their", "this", "to", "was", "were", "what",
    "when", "where", "which", "who", "why", "with", "you",
}
_BP_QUERY = re.compile(r"\b(?:bp|blood pressure|systolic|diastolic)\b", re.IGNORECASE)
_BP_PAIR = re.compile(r"(\d{2,3})\s*(?:/|over)\s*(\d{2,3})")
_BP_VALUE = re.compile(
    r"\b(?:bp|blood pressure)\s*(?:(?:is|was|[:=])\s*)?"
    r"(\d{2,3})\s*(?:/|over)\s*(\d{2,3})",
    re.IGNORECASE,
)
_LATEST_QUERY = re.compile(r"\b(?:last|latest|newest|most recent)\b", re.IGNORECASE)
_OBSERVATION_QUERIES = (
    (
        re.compile(r"\b(?:heart rate|hr|pulse)\b", re.IGNORECASE),
        re.compile(r"\b(?:heart rate|pulse)\b", re.IGNORECASE),
        "Heart rate",
        re.compile(
            r"\b(?:heart rate|hr|pulse)\s*(?:(?:is|was|[:=])\s*)?"
            r"(\d{1,3}(?:\.\d+)?)",
            re.IGNORECASE,
        ),
        "bpm",
    ),
    (
        re.compile(r"\b(?:spo2|oxygen saturation)\b", re.IGNORECASE),
        re.compile(r"\b(?:spo2|oxygen saturation)\b", re.IGNORECASE),
        "SpO2",
        re.compile(
            r"\b(?:spo2|oxygen saturation)\s*(?:(?:is|was|[:=])\s*)?"
            r"(\d{1,3}(?:\.\d+)?)\s*(?:%|percent)?",
            re.IGNORECASE,
        ),
        "%",
    ),
    (
        re.compile(r"\b(?:respiratory rate|rr)\b", re.IGNORECASE),
        re.compile(r"\b(?:respiratory rate|rr)\b", re.IGNORECASE),
        "Respiratory rate",
        re.compile(
            r"\b(?:respiratory rate|rr)\s*(?:(?:is|was|[:=])\s*)?"
            r"(\d{1,3}(?:\.\d+)?)",
            re.IGNORECASE,
        ),
        "/min",
    ),
    (
        re.compile(r"\b(?:temperature|temp)\b", re.IGNORECASE),
        re.compile(r"\b(?:temperature|temp)\b", re.IGNORECASE),
        "Temperature",
        re.compile(
            r"\b(?:temperature|temp)\s*(?:(?:is|was|[:=])\s*)?"
            r"(\d{2,3}(?:\.\d+)?)\s*(?:°?\s*C|degrees Celsius)?",
            re.IGNORECASE,
        ),
        "°C",
    ),
)
_MEDICATION_QUERY = re.compile(
    r"\b(?:medications?|meds|drugs?|prescriptions?|taking)\b",
    re.IGNORECASE,
)
_ECG_QUERY = re.compile(r"\b(?:ecg|electrocardiogram)\b", re.IGNORECASE)


def _normalize_history_term(token: str) -> str:
    if token.endswith("ies"):
        return token[:-3] + "y"
    if token.endswith("s") and len(token) > 3:
        return token[:-1]
    return token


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
            if isinstance(result, Mapping) and isinstance(
                result.get("history"), Mapping
            ):
                response_text = grounded
            else:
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
            "Answer only the specific question using the supplied records. Use one concise "
            "sentence of at most 20 words. Do not summarize the full history or include "
            "unrelated facts or timestamps. Do not diagnose, prescribe, recommend treatment, "
            "or add facts.",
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
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", candidate)
            if sentence.strip()
        ]
        if len(sentences) != 1 or len(candidate.split()) > 20:
            return None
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
        if any(
            term in normalized
            for term in (
                "history",
                "vital",
                "blood pressure",
                "bp",
                "heart rate",
                "pulse",
                "spo2",
                "oxygen saturation",
                "respiratory rate",
                "temperature",
                "ecg",
                "electrocardiogram",
                "encounter",
                "medication",
                "allerg",
                "record",
                "what happened",
            )
        ):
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
    def _history_answer(question: str, result: Mapping[str, Any]) -> str:
        history = result.get("history", {})
        if not isinstance(history, Mapping):
            return _NO_INFORMATION_ANSWER
        observations = history.get("observations", [])
        if not isinstance(observations, list):
            observations = []

        vital_answers = []
        if _BP_QUERY.search(question):
            bp_candidates = []
            split_readings: Dict[str, Dict[str, Any]] = {}
            for observation in observations:
                code = observation.get("code") or {}
                code_text = " ".join(
                    [str(code.get("text", ""))]
                    + [
                        str(item.get("display", ""))
                        for item in code.get("coding", [])
                    ]
                ).casefold()
                timestamp = str(
                    observation.get("effectiveDateTime")
                    or observation.get("date")
                    or ""
                )
                value_string = observation.get("valueString")
                direct_match = (
                    _BP_PAIR.search(str(value_string))
                    if re.search(r"\b(?:blood pressure|bp)\b", code_text)
                    and value_string is not None
                    else None
                )
                if direct_match:
                    bp_candidates.append(
                        (
                            timestamp,
                            direct_match.group(1),
                            direct_match.group(2),
                        )
                    )
                    continue
                quantity = observation.get("valueQuantity") or {}
                value = quantity.get("value")
                if value is None:
                    continue
                if "systolic" in code_text:
                    split_readings.setdefault(timestamp, {})["systolic"] = value
                elif "diastolic" in code_text:
                    split_readings.setdefault(timestamp, {})["diastolic"] = value
            for timestamp, reading in split_readings.items():
                if "systolic" in reading and "diastolic" in reading:
                    bp_candidates.append(
                        (
                            timestamp,
                            str(reading["systolic"]).removesuffix(".0"),
                            str(reading["diastolic"]).removesuffix(".0"),
                        )
                    )
            if not bp_candidates:
                for source in result.get("rag_results") or []:
                    match = _BP_VALUE.search(str(source.get("content", "")))
                    if match:
                        bp_candidates.append(
                            (
                                str(source.get("timestamp_utc", "")),
                                match.group(1),
                                match.group(2),
                            )
                        )
            if bp_candidates:
                timestamp, systolic, diastolic = max(
                    bp_candidates,
                    key=lambda item: item[0],
                )
                latest = "Latest " if _LATEST_QUERY.search(question) else ""
                citation = f" ({timestamp})" if timestamp else ""
                vital_answers.append(
                    f"{latest}BP: {systolic}/{diastolic} mmHg{citation}."
                )

        for (
            query_pattern,
            code_pattern,
            label,
            content_pattern,
            default_unit,
        ) in _OBSERVATION_QUERIES:
            if not query_pattern.search(question):
                continue
            candidates = []
            for observation in observations:
                code = observation.get("code") or {}
                code_text = " ".join(
                    [str(code.get("text", ""))]
                    + [
                        str(item.get("display", ""))
                        for item in code.get("coding", [])
                    ]
                )
                if not code_pattern.search(code_text):
                    continue
                quantity = observation.get("valueQuantity") or {}
                value = quantity.get("value", observation.get("valueString"))
                if value is None:
                    continue
                timestamp = str(
                    observation.get("effectiveDateTime")
                    or observation.get("date")
                    or ""
                )
                candidates.append(
                    (
                        timestamp,
                        value,
                        quantity.get("unit", ""),
                    )
                )
            if not candidates:
                for source in result.get("rag_results") or []:
                    match = content_pattern.search(
                        str(source.get("content", ""))
                    )
                    if match:
                        candidates.append(
                            (
                                str(source.get("timestamp_utc", "")),
                                match.group(1),
                                default_unit,
                            )
                        )
            if not candidates:
                continue
            timestamp, value, unit = max(candidates, key=lambda item: item[0])
            latest = "Latest " if _LATEST_QUERY.search(question) else ""
            detail = f" {unit}" if unit else ""
            citation = f" ({timestamp})" if timestamp else ""
            vital_answers.append(
                f"{latest}{label}: {value}{detail}{citation}."
            )
        if vital_answers:
            return " ".join(vital_answers)

        if _MEDICATION_QUERY.search(question):
            medications = history.get("active_medications", [])
            if not medications:
                medications = [
                    item
                    for item in history.get("medications", [])
                    if item.get("status") == "active"
                ]
            names = [
                str(item.get("medicationCodeableConcept", {}).get("text", "")).strip()
                for item in medications
            ]
            names = [name for name in names if name]
            if names:
                return "Current medications: " + "; ".join(names[:3]) + "."

        if _ECG_QUERY.search(question):
            reports = history.get("diagnostic_reports", [])
            if reports:
                report = max(
                    reports,
                    key=lambda item: str(
                        item.get("effectiveDateTime") or item.get("date") or ""
                    ),
                )
                detail = str(
                    report.get("conclusion")
                    or report.get("code", {}).get("text")
                    or ""
                ).strip()
                if detail:
                    timestamp = str(
                        report.get("effectiveDateTime") or report.get("date") or ""
                    )
                    citation = f" ({timestamp})" if timestamp else ""
                    return f"Latest ECG: {detail}{citation}."

        if re.search(r"\ballerg(?:y|ies)\b", question, re.IGNORECASE):
            allergies = history.get("allergies", [])
            if allergies:
                return "Documented allergies: " + "; ".join(
                    str(item) for item in allergies[:3]
                ) + "."

        query_terms = {
            _normalize_history_term(token)
            for token in re.findall(r"[a-z0-9]+", question.casefold())
            if _normalize_history_term(token) not in _HISTORY_QUERY_STOP_WORDS
        }
        best_match = None
        for source_rank, source in enumerate(result.get("rag_results") or []):
            content = str(source.get("content", "")).strip()
            section = str(source.get("section", ""))
            timestamp = str(source.get("timestamp_utc", ""))
            for sentence in re.split(r"(?<=[.!?])\s+", content):
                terms = set(re.findall(r"[a-z0-9]+", f"{section} {sentence}".casefold()))
                normalized_terms = {
                    _normalize_history_term(token) for token in terms
                }
                overlap = len(query_terms & normalized_terms)
                if overlap and (
                    best_match is None
                    or overlap > best_match[0]
                    or (overlap == best_match[0] and source_rank < best_match[1])
                ):
                    best_match = (overlap, source_rank, section, timestamp, sentence)
        if best_match is None:
            return _NO_INFORMATION_ANSWER
        _, _, section, timestamp, sentence = best_match
        citation = f"{section} ({timestamp}): " if section and timestamp else ""
        return f"{citation}{sentence}"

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
        history = result.get("history")
        if isinstance(history, Mapping):
            return NursingShiftAgent._history_answer(
                NursingShiftAgent._latest_user_text(state),
                result,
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
