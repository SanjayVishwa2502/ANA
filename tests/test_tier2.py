"""
Unit Tests for Tier 2: NLP, Redaction & Schema-Constrained DART Extraction
"""

import json
import unittest
from unittest.mock import Mock, patch

import requests

from tier2_nlp.redaction_engine import evaluate_redaction_recall
from tier2_nlp.redaction_pipeline import run_redaction
from tier2_nlp.dart_pipeline import (
    DARTNote,
    extract_dart_rule_based,
    format_to_dart_schema,
)
from tier2_nlp.dart_flowsheet_engine import (
    DARTFlowsheetEngine,
    DARTFlowsheetPayload,
)
from tier2_nlp.chunking_pipeline import chunk_clinical_note
from tier2_nlp.verbal_rollback import resolve_verbal_rollbacks
from tier2_nlp.asr_engine import DomainAdaptedASR, evaluate_wer

class TestTier2NLP(unittest.TestCase):
    def test_normalized_wer_reports_word_error_breakdown(self):
        result = evaluate_wer(
            "Patient is tachypneic and reports pain radiating to the left jaw.",
            "Patient is techipnic and reports pain radiating to theleft jaw.",
        )
        self.assertEqual(
            result,
            {
                "wer_percent": 27.27,
                "substitutions": 2,
                "deletions": 1,
                "insertions": 0,
                "reference_words": 11,
            },
        )
        punctuation_result = evaluate_wer("left-jaw pain", "left jaw pain")
        self.assertEqual(punctuation_result["wer_percent"], 0.0)

    def test_verbal_rollback_replaces_only_the_cancelled_clause(self):
        cases = (
            (
                "BP is 140 over 90. Administer 10 units of insulin... "
                "wait, scratch that, make that 5 units.",
                "10 units",
                "BP is 140 over 90.",
                "5 units",
            ),
            (
                "Start 500 mL normal saline, correction, 250 mL bolus.",
                "500 mL",
                None,
                "250 mL bolus",
            ),
            (
                "Patient denies chest pain, wait, scratch that, "
                "patient reports mild chest tightness.",
                "denies chest pain",
                None,
                "reports mild chest tightness",
            ),
        )
        for transcript, cancelled, preserved, replacement in cases:
            with self.subTest(transcript=transcript):
                result = resolve_verbal_rollbacks(transcript)
                self.assertTrue(result["rollback_triggered"])
                self.assertNotIn(cancelled, result["cleaned_transcript"])
                self.assertIn(replacement, result["cleaned_transcript"])
                if preserved:
                    self.assertIn(preserved, result["cleaned_transcript"])

    def test_ambiguous_rollback_lowers_confidence_for_review(self):
        result = resolve_verbal_rollbacks(
            "Administer 10 units of insulin, wait, scratch that."
        )
        self.assertNotIn("10 units", result["cleaned_transcript"])
        self.assertLess(result["rollback_confidence"], 0.85)

    def test_pii_redaction(self):
        text = "Patient Jonathan Harker, MRN48291 presented with acute diaphoresis."
        result = run_redaction(text)
        self.assertNotIn("MRN48291", result["scrubbed_text"])
        self.assertIn("<MEDICAL_RECORD_NUMBER>", result["scrubbed_text"])
        self.assertIn("<PERSON>", result["scrubbed_text"])
        self.assertEqual(result["patient_id"], "MRN48291")
        self.assertGreaterEqual(result["phi_detected_count"], 2)

    def test_planted_phi_recall_covers_names_mrn_phone_email_and_dates(self):
        cases = [
            {
                "text": (
                    "Patient Ava Example, MRN: 48291. Call 555-0198, "
                    "email ava@example.test. DOB 01/02/1980."
                ),
                "planted_phi": [
                    {"entity_type": "PERSON", "value": "Ava Example"},
                    {"entity_type": "MRN", "value": "MRN: 48291"},
                    {"entity_type": "PHONE_NUMBER", "value": "555-0198"},
                    {"entity_type": "EMAIL_ADDRESS", "value": "ava@example.test"},
                    {"entity_type": "DATE_TIME", "value": "01/02/1980"},
                ],
            }
        ]

        result = evaluate_redaction_recall(cases)

        self.assertEqual(result["recall_percent"], 100.0)
        self.assertEqual(result["detected_count"], 5)
        self.assertEqual(result["planted_count"], 5)

    def test_local_rule_parser_extracts_dart_and_discrete_vitals(self):
        note = (
            "Patient reports chest pain. BP 120/80, heart rate 76 bpm, SpO2 97%, "
            "RR 16, temperature 37.0 C. Administered aspirin 81 mg. "
            "Pain improved after medication. Taught patient to report worsening pain."
        )

        payload = DARTFlowsheetEngine(use_ollama=False).generate(note)

        self.assertTrue(payload.data)
        self.assertTrue(payload.action)
        self.assertTrue(payload.response)
        self.assertTrue(payload.teaching)
        for category in ("data", "action", "response", "teaching"):
            for item in getattr(payload, category):
                self.assertGreaterEqual(item.confidence, 0.0)
                self.assertLessEqual(item.confidence, 1.0)
                self.assertEqual(
                    item.status,
                    "GREEN" if item.confidence >= 0.85 else "RED",
                )
        self.assertEqual(payload.flowsheet_vitals.heart_rate_bpm.value, 76)
        self.assertEqual(payload.flowsheet_vitals.bp_systolic_mmhg.value, 120)
        self.assertEqual(payload.flowsheet_vitals.bp_diastolic_mmhg.value, 80)
        self.assertEqual(payload.flowsheet_vitals.spo2_percent.value, 97)
        self.assertEqual(payload.flowsheet_vitals.respiratory_rate_bpm.value, 16)
        self.assertEqual(payload.flowsheet_vitals.temperature_celsius.value, 37.0)
        self.assertTrue(all(item.confidence < 0.85 for item in payload.data))
        self.assertTrue(all(item.status == "RED" for item in payload.data))
        self.assertGreaterEqual(
            payload.flowsheet_vitals.heart_rate_bpm.confidence,
            0.85,
        )
        for _, vital in payload.flowsheet_vitals:
            if vital is not None:
                self.assertEqual(
                    vital.status,
                    "GREEN" if vital.confidence >= 0.85 else "RED",
                )
        self.assertEqual(payload.confidence_badge, "GREEN")
        self.assertTrue(payload.requires_manual_flag)

    def test_local_ollama_failure_falls_back_to_input_derived_parser(self):
        note = "Patient reports nausea. Administered ondansetron. Nausea improved."
        with patch(
            "tier2_nlp.dart_flowsheet_engine.requests.post",
            side_effect=requests.ConnectionError("Ollama is unavailable"),
        ) as post:
            payload = DARTFlowsheetEngine().generate(note)

        post.assert_called_once()
        self.assertEqual(
            post.call_args.args[0],
            "http://localhost:11434/api/chat",
        )
        self.assertTrue(any("nausea" in item.text.lower() for item in payload.data))
        self.assertTrue(any("ondansetron" in item.text.lower() for item in payload.action))
        self.assertNotIn(
            "Acutely diaphoretic",
            " ".join(item.text for item in payload.data),
        )

    def test_ollama_uses_strict_schema_and_zero_temperature(self):
        response = Mock()
        response.json.return_value = {
            "message": {
                "content": json.dumps(
                    {
                        "data": [
                            {
                                "text": "Patient reports pain.",
                                "confidence": 0.9,
                                "status": "GREEN",
                            }
                        ],
                        "action": [],
                        "response": [],
                        "teaching": [],
                        "flowsheet_vitals": {},
                        "overall_confidence": 0.9,
                        "overall_badge": "GREEN",
                        "uncertain_fields": [],
                        "requires_manual_flag": False,
                    }
                )
            }
        }
        with patch(
            "tier2_nlp.dart_flowsheet_engine.requests.post",
            return_value=response,
        ) as post:
            payload = DARTFlowsheetEngine().generate("Patient reports pain.")

        request_body = post.call_args.kwargs["json"]
        self.assertEqual(request_body["format"], DARTFlowsheetPayload.model_json_schema())
        self.assertEqual(request_body["options"]["temperature"], 0)
        self.assertEqual(payload.data[0].text, "Patient reports pain.")
        self.assertEqual(payload.overall_badge, "GREEN")

    def test_asr_runtime_profiles_select_hardware_aware_defaults(self):
        with patch.object(DomainAdaptedASR, "_load_model"):
            development = DomainAdaptedASR()
            benchmark = DomainAdaptedASR(runtime_profile="benchmark")
            faster = DomainAdaptedASR(backend="faster-whisper", device="cpu")
            faster_gpu = DomainAdaptedASR(
                backend="faster-whisper",
                device="cuda",
            )

        self.assertEqual(
            (development.runtime_profile, development.model_size),
            ("dev", "base"),
        )
        self.assertEqual(
            (benchmark.runtime_profile, benchmark.model_size),
            ("benchmark", "large-v3"),
        )
        self.assertEqual((faster.model_size, faster.compute_type), ("small", "int8"))
        self.assertEqual(faster_gpu.compute_type, "int8_float16")

    def test_rollback_redaction_and_local_dart_flow(self):
        note = (
            "Patient Ava Example, MRN48291. BP is 140 over 90. "
            "Administer 10 units of insulin... wait, scratch that, make that 5 units."
        )
        rollback = resolve_verbal_rollbacks(note)
        redaction = run_redaction(rollback["cleaned_transcript"])
        payload = DARTFlowsheetEngine(use_ollama=False).generate(
            redaction["scrubbed_text"]
        )

        self.assertNotIn("10 units", rollback["cleaned_transcript"])
        self.assertIn("BP is 140 over 90", rollback["cleaned_transcript"])
        self.assertNotIn("MRN48291", redaction["scrubbed_text"])
        self.assertIn("<MEDICAL_RECORD_NUMBER>", redaction["scrubbed_text"])
        self.assertTrue(any("5 units" in item.text for item in payload.action))
        self.assertEqual(payload.flowsheet_vitals.bp_systolic_mmhg.value, 140)
        self.assertEqual(payload.flowsheet_vitals.bp_diastolic_mmhg.value, 90)

    def test_dart_schema_validation(self):
        sample = (
            "Patient <PERSON>, <MEDICAL_RECORD_NUMBER>. At 1400 hours, vitals were BP 165/95. "
            "Administered 0.4 mg nitroglycerin. Monitored post dose."
        )
        dart = format_to_dart_schema(sample)
        # Verify schema conformity via Pydantic
        validated = DARTNote(**dart)
        self.assertGreaterEqual(validated.confidence_score, 0.85)
        self.assertTrue(validated.requires_manual_flag)
        self.assertTrue(len(validated.data) > 0)
        self.assertTrue(len(validated.action) > 0)
        self.assertIn(validated.confidence_badge, {"GREEN", "RED"})
        self.assertIsNotNone(validated.flowsheet_vitals)

    def test_legacy_dart_adapter_keeps_visual_writes_scored(self):
        dart = extract_dart_rule_based("Patient reports pain.")
        dart["data"].append("Heart rate: 72 bpm")
        dart["flowsheet_vitals"]["heart_rate_bpm"] = 72

        self.assertTrue(
            all(isinstance(item, dict) for item in dart["data"])
        )
        self.assertEqual(dart["data"][-1]["status"], "RED")
        self.assertEqual(dart["flowsheet_vitals"]["heart_rate_bpm"]["value"], 72)
        self.assertEqual(
            dart["flowsheet_vitals"]["heart_rate_bpm"]["status"],
            "RED",
        )
        self.assertTrue(dart["requires_manual_flag"])
        self.assertTrue(set(DARTNote.model_fields).issubset(dart))

    def test_tier1_handoff_is_accepted_by_both_tier2_stages(self):
        handoff = {
            "patient_id": "MRN48291",
            "source_modality": "TEXT",
            "anchor_method": "ROSTER_TAP",
            "raw_clinical_text": "Blood pressure 120/80; patient reports mild pain.",
            "timestamp": "2026-11-30T12:00:00+00:00",
            "offline_queued": False,
        }

        redaction = run_redaction(handoff)
        dart = format_to_dart_schema(
            redaction["scrubbed_text"],
            tier1_handoff=handoff,
        )

        self.assertEqual(redaction["tier1_handoff"], handoff)
        self.assertTrue(set(DARTNote.model_fields).issubset(dart))

    def test_nonclinical_utterance_is_not_filled_with_care_actions(self):
        dart = format_to_dart_schema("HI.")
        self.assertEqual(dart["data"], [])
        self.assertEqual(dart["action"], [])
        self.assertTrue(dart["requires_manual_flag"])
        self.assertLess(dart["confidence_score"], 0.85)

    def test_clinical_chunking(self):
        sample = (
            "CHIEF COMPLAINT: Chest pain.\n"
            "VITAL SIGNS: BP 120/80, HR 72.\n"
            "MEDICATIONS: Aspirin 81 mg."
        )
        chunks = chunk_clinical_note(sample)
        self.assertEqual(len(chunks), 3)
        sections = [c["section"] for c in chunks]
        self.assertIn("CHIEF COMPLAINT", sections)
        self.assertIn("VITAL SIGNS", sections)

if __name__ == "__main__":
    unittest.main()
