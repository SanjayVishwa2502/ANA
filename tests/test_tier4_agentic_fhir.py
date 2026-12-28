"""Focused tests for the patient-scoped Tier 4 store, MCP boundary, and shift agent."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from flask import Flask

from tier4_orchestration.langgraph_agent import NursingShiftAgent
from tier4_orchestration.mcp_tool_server import ClinicalMCPToolServer
from tier4_orchestration.mock_fhir_server import (
    DEFAULT_NURSE_ID,
    MockSmartOnFHIRStore,
    create_fhir_blueprint,
)


class _EmptyRAG:
    @staticmethod
    def retrieve_ranked_context(query, patient_id, top_k=4):
        return {"query": query, "patient_id": patient_id, "results": []}


class TestTier4LongitudinalFHIR(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.store = MockSmartOnFHIRStore(self.temp_dir.name)
        self.store.seed_default_data(limit=0)
        self.server = ClinicalMCPToolServer(self.store, rag_engine=_EmptyRAG())

    def test_seed_has_isolated_longitudinal_visits_and_persists(self):
        summary = self.store.get_patient_container_summary("MRN48291")
        self.assertEqual(
            [(item["id"], item["visit_type"], item["status"]) for item in summary["encounters"]],
            [
                ("ENC-2026-001", "OUTPATIENT", "DISCHARGED"),
                ("ENC-2026-002", "INPATIENT", "ACTIVE"),
            ],
        )
        self.assertIn(
            "Aspirin 81 mg PO daily",
            [item["medicationCodeableConcept"]["text"] for item in summary["active_medications"]],
        )
        self.assertEqual(len(summary["historical_medications"]), 0)
        history = self.server.call_tool(
            "lookup_patient_history",
            {"patient_id": "MRN48291", "query": "prior and current visits"},
            DEFAULT_NURSE_ID,
        )
        self.assertEqual(
            [item["id"] for item in history["history"]["encounters"]],
            ["ENC-2026-001", "ENC-2026-002"],
        )
        self.assertTrue(history["history"]["encounters"][0]["period"]["start"])
        other = self.store.get_patient_container_summary("MRN48292")
        self.assertEqual(other["observations"], [])
        self.assertEqual(other["medications"], [])
        self.store.start_encounter(
            "MRN48291", "ENC-2026-002-RECHECK", "INPATIENT", "Cardiology-Ward-B"
        )
        self.assertEqual(
            self.store.get_active_encounter_id("MRN48291"),
            "ENC-2026-002-RECHECK",
        )

        reopened = MockSmartOnFHIRStore(self.temp_dir.name)
        self.assertEqual(
            len(reopened.get_patient_container_summary("MRN48291")["encounters"]), 3
        )

    def test_mimic_csv_seed_hashes_identifiers_and_limits_rows(self):
        source = Path(self.temp_dir.name) / "mimic.csv"
        with source.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["subject_id", "hadm_id", "drug", "eventtype"])
            writer.writeheader()
            writer.writerow(
                {"subject_id": "100001", "hadm_id": "200001", "drug": "ExampleDrug", "eventtype": "new"}
            )
            writer.writerow(
                {"subject_id": "100002", "hadm_id": "200002", "drug": "OtherDrug", "eventtype": "new"}
            )
            writer.writerow(
                {"subject_id": "100003", "hadm_id": "200003", "drug": "IgnoredDrug", "eventtype": "new"}
            )

        result = self.store.seed_default_data(limit=2, source_csv=source)

        self.assertEqual(result["mimic_rows_read"], 2)
        mimic_ids = [
            path.stem for path in (Path(self.temp_dir.name) / "patients").glob("MIMIC-*.json")
        ]
        self.assertEqual(len(mimic_ids), 2)
        for patient_id in mimic_ids:
            summary = self.store.get_patient_container_summary(patient_id)
            self.assertEqual(summary["patient"]["demographics"]["source"], "MIMIC-IV de-identified sample")

    def test_rbac_revoke_and_cross_visit_interaction_are_audited(self):
        with self.assertRaises(PermissionError):
            self.server.call_tool(
                "check_medication_interaction",
                {"patient_id": "MRN48291", "proposed_drug": "Heparin"},
                "UnauthorizedNurse",
            )

        result = self.server.call_tool(
            "check_medication_interaction",
            {"patient_id": "MRN48291", "proposed_drug": "Heparin"},
            DEFAULT_NURSE_ID,
        )

        self.assertEqual(len(result["interaction_signals"]), 1)
        self.assertIn("Aspirin 81 mg PO daily", result["active_medications"])
        self.assertIn("Administrative formulary", result["disclaimer"])
        self.assertEqual(len(result["_audit_event"]["payload_sha256"]), 64)
        audit_events = [
            json.loads(line)
            for line in self.store.audit_path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(audit_events), 2)
        self.assertEqual(audit_events[-1]["tool_name"], "check_medication_interaction")
        self.assertEqual(audit_events[-1]["event_type"], "MED_CHECK_EXECUTED")
        self.assertEqual(audit_events[-1]["status"], "SUCCESS")
        self.assertEqual(len(audit_events[-1]["arguments_sha256"]), 64)
        self.assertEqual(len(audit_events[-1]["response_sha256"]), 64)

        self.store.revoke_access(DEFAULT_NURSE_ID, "MRN48291")
        with self.assertRaises(PermissionError):
            self.store.check_access(DEFAULT_NURSE_ID, "MRN48291", "READ")

    def test_mcp_allow_list_jsonrpc_and_hitl_discharge_gates(self):
        self.assertEqual(
            [tool["name"] for tool in self.server.list_tools()],
            [
                "lookup_patient_history",
                "check_medication_interaction",
                "submit_flowsheet_entry",
            ],
        )
        unknown = self.server.handle_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "delete_patient",
                    "arguments": {"patient_id": "MRN48291"},
                    "actor_id": DEFAULT_NURSE_ID,
                },
            }
        )
        self.assertEqual(unknown["error"]["code"], -32601)

        payload = {
            "requires_manual_flag": True,
            "flowsheet_vitals": {"heart_rate_bpm": {"value": 82}},
            "data": [{"text": "Nurse-reviewed note"}],
        }
        arguments = {
            "patient_id": "MRN48291",
            "encounter_id": "ENC-2026-002",
            "approved_payload": payload,
            "hitl_approved": False,
        }
        with self.assertRaises(PermissionError):
            self.server.call_tool("submit_flowsheet_entry", arguments, DEFAULT_NURSE_ID)

        arguments["hitl_approved"] = True
        saved = self.server.call_tool(
            "submit_flowsheet_entry", arguments, DEFAULT_NURSE_ID
        )
        self.assertEqual(len(saved["observations"]), 1)
        self.assertEqual(saved["document_reference"]["resourceType"], "DocumentReference")
        self.assertEqual(saved["_audit_event"]["event_type"], "FLOWSHEET_WRITTEN")
        self.store.close_encounter("MRN48291", "ENC-2026-002")
        with self.assertRaises(PermissionError):
            self.server.call_tool("submit_flowsheet_entry", arguments, DEFAULT_NURSE_ID)

    def test_fhir_routes_require_grant_and_support_direct_in_process_calls(self):
        app = Flask(__name__)
        app.register_blueprint(create_fhir_blueprint(self.store))
        client = app.test_client()

        denied = client.get("/fhir/Patient/MRN48291")
        self.assertEqual(denied.status_code, 403)
        patient = client.get(
            "/fhir/Patient/MRN48291",
            headers={"X-Actor-ID": DEFAULT_NURSE_ID},
        )
        self.assertEqual(patient.status_code, 200)
        created_encounter = client.post(
            "/fhir/Encounter",
            headers={"X-Actor-ID": DEFAULT_NURSE_ID},
            json={
                "subject": {"reference": "Patient/MRN48291"},
                "visit_type": "OUTPATIENT",
            },
        )
        self.assertEqual(created_encounter.status_code, 201)
        self.assertEqual(created_encounter.get_json()["status"], "ACTIVE")
        observation = client.post(
            "/fhir/Observation",
            headers={"X-Actor-ID": DEFAULT_NURSE_ID},
            json={
                "patient_id": "MRN48291",
                "encounter_id": "ENC-2026-002",
                "status": "final",
                "code": {"text": "Test vital"},
                "valueQuantity": {"value": 70, "unit": "/min"},
            },
        )
        self.assertEqual(observation.status_code, 201)
        encounters = self.store.handle_fhir_request(
            "GET",
            "/fhir/Encounter",
            query={"patient": "MRN48291"},
            actor_id=DEFAULT_NURSE_ID,
        )[0]
        self.assertEqual(len(encounters["entry"]), 3)


class TestTier4ShiftAgent(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.store = MockSmartOnFHIRStore(self.temp_dir.name)
        self.store.seed_default_data(limit=0)
        self.agent = NursingShiftAgent(
            tool_server=ClinicalMCPToolServer(self.store, rag_engine=_EmptyRAG()),
            ollama_timeout=0.01,
        )

    def test_multiturn_memory_retains_patient_encounter_and_pending_draft(self):
        thread_id = "12-hour-shift-test"
        draft = {
            "requires_manual_flag": True,
            "flowsheet_vitals": {},
            "data": [{"text": "Pending nurse review"}],
        }
        first = self.agent.invoke(
            "Retrieve the patient's vital signs and ECG history.",
            thread_id=thread_id,
            patient_id="MRN48291",
            encounter_id="ENC-2026-002",
            pending_dart_draft=draft,
            nurse_id=DEFAULT_NURSE_ID,
        )
        second = self.agent.invoke(
            "Check medication interaction for Heparin.",
            thread_id=thread_id,
        )

        self.assertEqual(second["patient_id"], "MRN48291")
        self.assertEqual(second["encounter_id"], "ENC-2026-002")
        self.assertEqual(second["pending_dart_draft"], draft)
        self.assertEqual(len(second["messages"]), 4)
        self.assertEqual(
            second["active_tools_called"],
            ["lookup_patient_history", "check_medication_interaction"],
        )
        self.assertEqual(len(second["audit_events"]), 2)
        self.assertEqual(
            second["audit_events"][0]["event_type"],
            "PATIENT_HISTORY_ACCESSED",
        )
        self.assertEqual(len(first["messages"]), 2)

    def test_samd_guardrail_deflects_without_calling_a_tool(self):
        state = self.agent.invoke(
            "Diagnose what condition is causing these symptoms.",
            thread_id="guardrail-test",
            patient_id="MRN48291",
            encounter_id="ENC-2026-002",
        )

        self.assertTrue(state["samd_guardrail_triggered"])
        self.assertIn("cannot diagnose", state["response_text"])
        self.assertEqual(state.get("active_tools_called", []), [])
        self.assertEqual(state.get("audit_events", []), [])

    def test_history_reply_contains_only_requested_latest_vital(self):
        cases = (
            ("What was the latest BP?", "Latest BP: 165/95 mmHg", ("HR", "SpO2")),
            (
                "What is the latest heart rate?",
                "Latest Heart rate: 135",
                ("BP", "SpO2"),
            ),
        )
        for index, (question, expected, excluded) in enumerate(cases):
            with self.subTest(question=question):
                with patch.object(self.agent, "_ollama_plan", return_value=None):
                    state = self.agent.invoke(
                        question,
                        thread_id=f"focused-history-{index}",
                        patient_id="MRN48291",
                        nurse_id=DEFAULT_NURSE_ID,
                    )

                self.assertIn(expected, state["response_text"])
                for detail in excluded:
                    self.assertNotIn(detail, state["response_text"])
                self.assertNotIn("Encounter timestamps", state["response_text"])

    def test_history_reply_answers_multiple_requested_vitals_without_extra_values(self):
        result = {
            "history": {
                "observations": [
                    {
                        "code": {"text": "Blood pressure"},
                        "valueString": "165/95",
                        "effectiveDateTime": "2026-12-01T12:00:00Z",
                    },
                    {
                        "code": {"text": "Heart rate"},
                        "valueQuantity": {"value": 75, "unit": "bpm"},
                        "effectiveDateTime": "2026-12-01T12:00:00Z",
                    },
                    {
                        "code": {"text": "SpO2"},
                        "valueQuantity": {"value": 89, "unit": "%"},
                        "effectiveDateTime": "2026-12-01T12:00:00Z",
                    },
                ]
            }
        }

        answer = self.agent._history_answer(
            "What are the latest BP and heart rate?", result
        )

        self.assertIn("Latest BP: 165/95 mmHg", answer)
        self.assertIn("Latest Heart rate: 75 bpm", answer)
        self.assertNotIn("SpO2", answer)

    def test_history_reply_says_no_information_for_unmatched_question(self):
        with patch.object(self.agent, "_ollama_plan", return_value=None):
            state = self.agent.invoke(
                "Does this patient have allergies?",
                thread_id="unmatched-history-question",
                patient_id="MRN48291",
                nurse_id=DEFAULT_NURSE_ID,
            )

        self.assertEqual(state["response_text"], "No information available.")

    def test_history_reply_uses_ranked_evidence_when_structured_data_is_missing(self):
        result = {
            "history": {"observations": []},
            "rag_results": [
                {
                    "section": "VITAL SIGNS",
                    "timestamp_utc": "2026-12-01T12:00:00Z",
                    "content": "BP 122/80 mmHg; HR 72 bpm.",
                },
                {
                    "section": "ALLERGIES",
                    "timestamp_utc": "2026-12-01T12:00:00Z",
                    "content": "Allergies: penicillin.",
                },
            ],
        }

        bp_answer = self.agent._history_answer("What is the latest BP?", result)
        allergy_answer = self.agent._history_answer(
            "Does this patient have allergies?", result
        )

        self.assertIn("Latest BP: 122/80 mmHg", bp_answer)
        self.assertNotIn("HR 72", bp_answer)
        self.assertIn("penicillin", allergy_answer)

    def test_history_reply_ignores_stop_words_when_matching_evidence(self):
        answer = self.agent._history_answer(
            "Does this patient have allergies?",
            {
                "history": {},
                "rag_results": [
                    {
                        "section": "VITAL SIGNS",
                        "timestamp_utc": "2026-12-01T12:00:00Z",
                        "content": "No elevated blood pressure was recorded.",
                    }
                ],
            },
        )

        self.assertEqual(answer, "No information available.")

    def test_agent_shift_endpoint_and_panel_are_wired(self):
        from web_ui.app import app as web_app

        with patch("web_ui.app._get_shift_agent", return_value=self.agent):
            client = web_app.test_client()
            response = client.post(
                "/api/agent_shift",
                json={
                    "message": "Diagnose this condition.",
                    "patient_id": "MRN48291",
                    "nurse_id": DEFAULT_NURSE_ID,
                    "thread_id": "web-shift-test",
                },
            )
            page = client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["samd_guardrail_triggered"])
        self.assertIn(b'id="agentShiftPanel"', page.data)


if __name__ == "__main__":
    unittest.main()
