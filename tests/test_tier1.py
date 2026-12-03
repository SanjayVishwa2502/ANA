"""
Unit Tests for Tier 1: Multimodal Perception Layer
"""

import unittest
import cv2
import numpy as np
from tier1_perception.audio_pipeline import (
    PatientContextAnchor,
    run_perception_pipeline,
    transcribe_audio,
    verbal_error_recovery,
    verify_patient_context_anchoring,
)
from main.ana_master_pipeline import node_tier1_perception

class TestTier1Perception(unittest.TestCase):
    def test_verbal_error_recovery_correction(self):
        text = "I immediately administered 10... wait, 0.4 milligrams of sublingual nitroglycerin"
        cleaned, corrections = verbal_error_recovery(text)
        self.assertIn("0.4 milligrams", cleaned)
        self.assertNotIn("10...", cleaned)
        self.assertEqual(len(corrections), 1)

    def test_verbal_error_recovery_clean_text(self):
        text = "Administered 0.4 mg nitroglycerin without complications."
        cleaned, corrections = verbal_error_recovery(text)
        self.assertEqual(cleaned, text)
        self.assertEqual(len(corrections), 0)

    def test_run_perception_pipeline(self):
        res = run_perception_pipeline()
        self.assertIn("cleaned_transcript", res)
        self.assertEqual(res["cleaned_transcript"], "")
        self.assertFalse(res["patient_context_anchor"]["anchored"])

    def test_voice_trigger_supports_mrn_digit_words(self):
        result = verify_patient_context_anchoring(
            "Patient medical record number four eight two nine one has chest pain."
        )
        self.assertTrue(result["anchored"])
        self.assertEqual(result["anchored_mrn"], "MRN48291")

    def test_scanner_mrn_anchors_without_voice_trigger(self):
        result = verify_patient_context_anchoring("HI.", declared_mrn="MRN48291")
        self.assertTrue(result["anchored"])
        self.assertEqual(result["anchor_method"], "QR_SCAN")

    def test_scanner_mrn_accepts_bare_spoken_digit_sequence(self):
        result = verify_patient_context_anchoring(
            "Four eight two nine one, patient has chest pain.",
            declared_mrn="MRN48291",
        )
        self.assertTrue(result["anchored"])
        self.assertEqual(result["anchored_mrn"], "MRN48291")

    def test_missing_audio_does_not_create_clinical_transcript(self):
        self.assertEqual(transcribe_audio("missing-audio.wav"), "")

    def test_text_mode_skips_audio_transcription(self):
        result = node_tier1_perception({
            "input_mode": "text",
            "audio_path": "",
            "patient_id": "MRN48291",
            "manual_transcript": "Patient has chest pain.",
        })
        self.assertEqual(result["speech_timestamps"], [])
        self.assertEqual(result["raw_transcript"], "Patient has chest pain.")
        self.assertEqual(result["patient_context_anchor"]["anchored_mrn"], "MRN48291")

    def test_roster_tap_anchors_patient_without_other_inputs(self):
        result = PatientContextAnchor().process_input(
            selected_patient_id="Bed 1",
            current_time=10,
        )
        self.assertEqual(result["status"], "ANCHORED")
        self.assertEqual(result["active_patient_id"], "MRN48291")
        self.assertEqual(result["anchor_method"], "ROSTER_TAP")
        self.assertEqual(result["expires_in_seconds"], 180)

    def test_qr_image_bytes_anchor_without_voice(self):
        qr_image = cv2.QRCodeEncoder_create().encode("MRN48291")
        qr_image = cv2.resize(qr_image, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
        qr_image = cv2.copyMakeBorder(
            qr_image, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
        image_bytes = cv2.imencode(".png", qr_image)[1].tobytes()

        result = PatientContextAnchor().process_input(
            image_input=image_bytes,
            current_time=10,
        )
        self.assertEqual(result["status"], "ANCHORED")
        self.assertEqual(result["active_patient_id"], "MRN48291")
        self.assertEqual(result["anchor_method"], "QR_SCAN")

    def test_voice_trigger_strips_roster_name_prefix(self):
        result = PatientContextAnchor().process_input(
            audio_transcript="Charting for Mr. Harker, patient reports chest pain.",
            current_time=10,
        )
        self.assertEqual(result["active_patient_id"], "MRN48291")
        self.assertEqual(result["anchor_method"], "VOICE_TRIGGER")
        self.assertEqual(result["cleaned_clinical_text"], "patient reports chest pain.")

    def test_voice_trigger_accepts_patient_number_and_bed_name(self):
        patient_number = PatientContextAnchor().process_input(
            audio_transcript="Patient 48291. Reports pain.",
            current_time=10,
        )
        bed_and_name = PatientContextAnchor().process_input(
            audio_transcript="Bed 1 Jonathan Harker, reports pain.",
            current_time=10,
        )
        self.assertEqual(patient_number["active_patient_id"], "MRN48291")
        self.assertEqual(patient_number["cleaned_clinical_text"], "Reports pain.")
        self.assertEqual(bed_and_name["active_patient_id"], "MRN48291")
        self.assertEqual(bed_and_name["cleaned_clinical_text"], "reports pain.")

    def test_active_session_refresh_and_expiry(self):
        session = PatientContextAnchor()
        session.process_input(selected_patient_id="Bed 1", current_time=10)

        refreshed = session.process_input(
            audio_transcript="Blood pressure is 120 over 80.",
            current_time=100,
        )
        expired = session.process_input(audio_transcript="Hi.", current_time=281)

        self.assertEqual(refreshed["anchor_method"], "ACTIVE_SESSION")
        self.assertEqual(refreshed["last_activity_timestamp"], 100)
        self.assertEqual(expired["status"], "UNANCHORED")
        self.assertTrue(expired["session_expired"])
        self.assertIsNone(expired["active_patient_id"])

    def test_unanchored_utterance_has_clear_payload(self):
        result = PatientContextAnchor().process_input(
            audio_transcript="Hi.",
            current_time=10,
        )
        self.assertEqual(result["status"], "UNANCHORED")
        self.assertEqual(
            result["message"],
            "Please select a bed, scan a wristband QR, or state the Bed/MRN first.",
        )

if __name__ == "__main__":
    unittest.main()
