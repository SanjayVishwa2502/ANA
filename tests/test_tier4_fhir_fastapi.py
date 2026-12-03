"""In-process FastAPI and MCP HTTP interoperability tests."""

import base64
import tempfile
import unittest

from fastapi.testclient import TestClient

from tier4_orchestration.fhir_fastapi_server import create_fhir_app
from tier4_orchestration.langgraph_agent import NursingShiftAgent
from tier4_orchestration.mcp_tool_server import ClinicalMCPToolServer
from tier4_orchestration.mock_fhir_server import (
    DEFAULT_NURSE_ID,
    MockSmartOnFHIRStore,
)


class _EmptyRAG:
    @staticmethod
    def retrieve_ranked_context(query, patient_id, top_k=4):
        return {"query": query, "patient_id": patient_id, "results": []}


class TestFastAPIMockFHIR(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.store = MockSmartOnFHIRStore(self.temp_dir.name)
        self.store.seed_default_data(limit=0)
        self.app = create_fhir_app(self.store)
        self.client = TestClient(self.app)
        self.mcp = ClinicalMCPToolServer(
            self.store,
            rag_engine=_EmptyRAG(),
            fhir_app=self.app,
        )
        self.headers = {"X-Actor-Id": DEFAULT_NURSE_ID}

    def test_smart_discovery_capability_and_patient_operation_outcomes(self):
        smart = self.client.get("/fhir/.well-known/smart-configuration")
        self.assertEqual(smart.status_code, 200)
        self.assertIn("permission-patient", smart.json()["capabilities"])
        metadata = self.client.get("/fhir/metadata").json()
        self.assertEqual(metadata["resourceType"], "CapabilityStatement")
        self.assertEqual(metadata["fhirVersion"], "4.0.1")
        self.assertTrue(
            {"Patient", "Observation", "DocumentReference", "MedicationRequest"}
            <= {resource["type"] for resource in metadata["rest"][0]["resource"]}
        )

        patient = self.client.get(
            "/fhir/Patient/MRN48291", headers=self.headers
        ).json()
        self.assertEqual(patient["resourceType"], "Patient")
        self.assertEqual(patient["identifier"][0]["value"], "MRN48291")
        self.assertEqual(patient["name"][0]["text"], "Jonathan Harker")
        self.assertTrue(patient["active"])
        missing = self.client.get("/fhir/Patient/UNKNOWN")
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(missing.json()["resourceType"], "OperationOutcome")
        unauthorized = self.client.get("/fhir/Patient/MRN48291")
        self.assertEqual(unauthorized.status_code, 403)
        self.assertEqual(unauthorized.json()["resourceType"], "OperationOutcome")

    def test_seeded_fhir_bundles_have_loinc_vitals_and_document_shape(self):
        observations = self.client.get(
            "/fhir/Observation",
            params={"patient": "MRN48291"},
            headers=self.headers,
        ).json()
        self.assertEqual(observations["resourceType"], "Bundle")
        self.assertEqual(observations["type"], "searchset")
        resources = [entry["resource"] for entry in observations["entry"]]
        codes = {
            coding["code"]
            for resource in resources
            for coding in resource["code"]["coding"]
        }
        self.assertTrue({"8867-4", "8480-6", "8462-4", "2708-6"} <= codes)
        self.assertTrue(
            all(resource["subject"]["reference"] == "Patient/MRN48291" for resource in resources)
        )
        self.assertTrue(all(resource.get("effectiveDateTime") for resource in resources))
        self.assertTrue(all(resource.get("valueQuantity") for resource in resources))

        documents = self.client.get(
            "/fhir/DocumentReference",
            params={"patient": "MRN48291"},
            headers=self.headers,
        ).json()
        self.assertEqual(documents["resourceType"], "Bundle")
        self.assertEqual(documents["type"], "searchset")

        medications = self.client.get(
            "/fhir/MedicationRequest",
            params={"patient": "MRN48291"},
            headers=self.headers,
        ).json()
        medication_names = {
            entry["resource"]["medicationCodeableConcept"]["text"]
            for entry in medications["entry"]
        }
        self.assertIn("Aspirin 81 mg PO daily", medication_names)

    def test_observation_and_document_posts_persist_and_enforce_rbac_hitl(self):
        observation = {
            "resourceType": "Observation",
            "status": "final",
            "code": {"text": "Heart rate"},
            "subject": {"reference": "Patient/MRN48291"},
            "encounter": {"reference": "Encounter/ENC-2026-002"},
            "effectiveDateTime": "2026-12-02T10:00:00Z",
            "valueQuantity": {"value": 82, "unit": "/min"},
        }
        denied = self.client.post("/fhir/Observation", json=observation)
        self.assertEqual(denied.status_code, 403)
        self.assertEqual(denied.json()["resourceType"], "OperationOutcome")

        created = self.client.post(
            "/fhir/Observation",
            json=observation,
            headers=self.headers,
        )
        self.assertEqual(created.status_code, 201)
        self.assertIn("Location", created.headers)
        self.assertEqual(created.json()["code"]["coding"][0]["code"], "8867-4")
        readings = self.client.get(
            "/fhir/Observation",
            params={"patient": "MRN48291"},
            headers=self.headers,
        ).json()["entry"]
        self.assertTrue(any(
            entry["resource"]["id"] == created.json()["id"]
            for entry in readings
        ))

        document = {
            "resourceType": "DocumentReference",
            "status": "current",
            "type": {"text": "Nurse-approved DART note"},
            "subject": {"reference": "Patient/MRN48291"},
            "encounter": {"reference": "Encounter/ENC-2026-002"},
            "date": "2026-12-02T10:01:00Z",
            "content": [{
                "attachment": {
                    "contentType": "application/json",
                    "data": base64.b64encode(b'{"data":"reviewed"}').decode("ascii"),
                }
            }],
        }
        rejected = self.client.post(
            "/fhir/DocumentReference",
            json=document,
            headers=self.headers,
        )
        self.assertEqual(rejected.status_code, 403)
        document["meta"] = {"tag": [{"system": "urn:ana:hitl", "code": "approved"}]}
        saved = self.client.post(
            "/fhir/DocumentReference",
            json=document,
            headers=self.headers,
        )
        self.assertEqual(saved.status_code, 201)
        docs = self.client.get(
            "/fhir/DocumentReference",
            params={"patient": "MRN48291"},
            headers=self.headers,
        ).json()["entry"]
        saved_doc = next(
            item["resource"] for item in docs
            if item["resource"]["id"] == saved.json()["id"]
        )
        attachment = saved_doc["content"][0]["attachment"]
        self.assertEqual(attachment["title"], "Approved Nursing DART Note")
        self.assertEqual(
            base64.b64decode(attachment["data"]),
            b'{"data":"reviewed"}',
        )

    def test_mcp_uses_httpx_asgi_for_reads_and_writes(self):
        created_observation = self.client.post(
            "/fhir/Observation",
            headers=self.headers,
            json={
                "resourceType": "Observation",
                "status": "final",
                "code": {"text": "Heart rate"},
                "subject": {"reference": "Patient/MRN48291"},
                "encounter": {"reference": "Encounter/ENC-2026-002"},
                "valueQuantity": {"value": 79, "unit": "/min"},
            },
        )
        self.assertEqual(created_observation.status_code, 201)
        api_document = self.client.post(
            "/fhir/DocumentReference",
            headers=self.headers,
            json={
                "resourceType": "DocumentReference",
                "status": "current",
                "type": {"text": "Nurse-approved DART note"},
                "subject": {"reference": "Patient/MRN48291"},
                "encounter": {"reference": "Encounter/ENC-2026-002"},
                "hitl_approved": True,
                "content": [{
                    "attachment": {
                        "contentType": "application/json",
                        "data": base64.b64encode(b'{"data":"via API"}').decode("ascii"),
                    }
                }],
            },
        )
        self.assertEqual(api_document.status_code, 201)
        interaction = self.mcp.call_tool(
            "check_medication_interaction",
            {"patient_id": "MRN48291", "proposed_drug": "Heparin"},
            DEFAULT_NURSE_ID,
        )
        self.assertTrue(interaction["interaction_signals"])
        self.assertIn("Aspirin 81 mg PO daily", interaction["active_medications"])

        saved = self.mcp.call_tool(
            "submit_flowsheet_entry",
            {
                "patient_id": "MRN48291",
                "encounter_id": "ENC-2026-002",
                "approved_payload": {
                    "requires_manual_flag": False,
                    "flowsheet_vitals": {"heart_rate_bpm": {"value": 90}},
                    "data": [{"text": "Nurse approved DART"}],
                },
                "hitl_approved": True,
            },
            DEFAULT_NURSE_ID,
        )
        self.assertEqual(saved["observations"][0]["code"]["coding"][0]["code"], "8867-4")
        history = self.mcp.call_tool(
            "lookup_patient_history",
            {"patient_id": "MRN48291", "query": "heart rate and DART note"},
            DEFAULT_NURSE_ID,
        )
        self.assertTrue(any(
            item["id"] == created_observation.json()["id"]
            for item in history["history"]["observations"]
        ))
        self.assertTrue(any(
            item["id"] == api_document.json()["id"]
            for item in history["history"]["document_references"]
        ))
        self.assertTrue(any(
            item["id"] == saved["document_reference"]["id"]
            for item in history["history"]["document_references"]
        ))
        self.assertTrue(any(
            item["id"] == saved["observations"][0]["id"]
            for item in history["history"]["observations"]
        ))
        agent = NursingShiftAgent(
            tool_server=self.mcp,
            ollama_timeout=0.01,
        )
        agent_state = agent.invoke(
            "Retrieve the patient's latest vital signs and ECG history.",
            thread_id="fastapi-mcp-agent-test",
            patient_id="MRN48291",
            encounter_id="ENC-2026-002",
            nurse_id=DEFAULT_NURSE_ID,
        )
        self.assertIn(
            saved["observations"][0]["id"],
            [item["id"] for item in agent_state["tool_result"]["history"]["observations"]],
        )
        self.assertTrue(agent_state["tool_result"]["history"]["diagnostic_reports"])


if __name__ == "__main__":
    unittest.main()
