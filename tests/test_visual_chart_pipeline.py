"""Tests for asynchronous visual chart preprocessing, anchoring, and Tier 2 handoff."""

import io
import json
import time
import unittest
from unittest.mock import Mock, patch

import pymupdf
import requests
from PIL import Image

from tier1_perception.audio_pipeline import PatientContextAnchor
from tier1_perception.visual_chart_pipeline import (
    VisualChartPipeline,
    _run_tier2,
    extract_chart_with_qwen_vl,
    preprocess_visual_input,
)


def _image_bytes(width=320, height=240):
    output = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(output, format="PNG")
    return output.getvalue()


def _chart_response(header_mrn="MRN48291"):
    return {
        "chart_type": "VITAL_MONITOR",
        "detected_header_mrn": header_mrn,
        "discrete_flowsheet": {
            "heart_rate_bpm": 135,
            "bp_systolic_mmhg": 165,
            "bp_diastolic_mmhg": 95,
            "spo2_percent": 89,
            "respiratory_rate_bpm": None,
            "temperature_celsius": None,
            "iv_drug_name": None,
            "iv_rate_ml_hr": None,
        },
        "clinical_observation_summary": (
            "MRN48291 monitor shows HR 135 bpm and SpO2 89 percent."
        ),
        "field_confidence": 0.91,
        "low_confidence_fields": [],
    }


def _extractor_with_header(header_mrn):
    def extract(image, **options):
        if not image or "mock_vlm_response" not in options:
            raise AssertionError("visual worker must pass image data and the mock fallback")
        return _chart_response(header_mrn)

    return extract


class TestVisualChartPipeline(unittest.TestCase):
    def wait_for_job(self, pipeline, job_id):
        deadline = time.monotonic() + 5
        result = pipeline.get_visual_chart_job(job_id)
        while result["status"] == "PROCESSING" and time.monotonic() < deadline:
            time.sleep(0.01)
            result = pipeline.get_visual_chart_job(job_id)
        self.assertNotEqual(result["status"], "PROCESSING", "visual job did not finish")
        return result

    def test_preprocess_resizes_oversized_images(self):
        page = preprocess_visual_input(_image_bytes(width=2500, height=1000))[0]
        with Image.open(io.BytesIO(page)) as decoded:
            self.assertEqual(decoded.size, (1920, 768))

    def test_preprocess_renders_every_pdf_page(self):
        document = pymupdf.open()
        document.new_page().insert_text((72, 72), "Vitals page one")
        document.new_page().insert_text((72, 72), "Vitals page two")
        pdf_bytes = document.tobytes()
        document.close()

        pages = preprocess_visual_input(pdf_bytes)

        self.assertEqual(len(pages), 2)
        self.assertTrue(all(page.startswith(b"\x89PNG") for page in pages))

    def test_qwen_request_uses_json_temperature_and_explicit_mock_fallback(self):
        with patch(
            "tier1_perception.visual_chart_pipeline.requests.post",
            side_effect=requests.ConnectionError("Ollama is offline"),
        ):
            result = extract_chart_with_qwen_vl(
                _image_bytes(),
                mock_vlm_response=_chart_response(),
            )
        self.assertEqual(result["discrete_flowsheet"]["heart_rate_bpm"], 135)

        response = Mock()
        response.json.return_value = {
            "message": {"content": json.dumps(_chart_response())}
        }
        with patch("tier1_perception.visual_chart_pipeline.requests.post", return_value=response) as post:
            extract_chart_with_qwen_vl(_image_bytes(), fallback_models=())
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "qwen2.5vl:3b")
        self.assertEqual(payload["format"], "json")
        self.assertEqual(payload["options"]["temperature"], 0.0)
        self.assertIn("images", payload["messages"][0])

    def test_qwen_tries_configured_fallback_model(self):
        unavailable = Mock()
        unavailable.raise_for_status.side_effect = requests.HTTPError("model not found")
        available = Mock()
        available.json.return_value = {
            "message": {"content": json.dumps(_chart_response())}
        }
        with patch(
            "tier1_perception.visual_chart_pipeline.requests.post",
            side_effect=(unavailable, available),
        ) as post:
            result = extract_chart_with_qwen_vl(
                _image_bytes(),
                model="qwen3-vl:4b",
                fallback_models=("qwen2.5vl:3b",),
            )

        self.assertEqual(result["chart_type"], "VITAL_MONITOR")
        self.assertEqual(post.call_count, 2)
        self.assertEqual(post.call_args_list[0].kwargs["json"]["model"], "qwen3-vl:4b")
        self.assertEqual(post.call_args_list[1].kwargs["json"]["model"], "qwen2.5vl:3b")

    def test_active_patient_qr_mismatch_halts_before_vlm(self):
        anchor = PatientContextAnchor()
        anchor.process_input(selected_patient_id="Bed 1")
        extractor = Mock(side_effect=AssertionError("VLM must not run on QR mismatch"))
        pipeline = VisualChartPipeline(
            qr_detector=lambda _: "MRN48292",
            vlm_extractor=extractor,
        )
        try:
            job_id = pipeline.submit_visual_chart_async(
                _image_bytes(),
                anchor_session=anchor,
            )
            result = self.wait_for_job(pipeline, job_id)
        finally:
            pipeline.shutdown()

        self.assertEqual(result["status"], "CONTEXT_MISMATCH_ALERT")
        self.assertEqual(result["active_patient_id"], "MRN48291")
        self.assertEqual(result["detected_patient_id"], "MRN48292")
        extractor.assert_not_called()

    @patch(
        "tier1_perception.visual_chart_pipeline._run_tier2",
        return_value={
            "redaction": {},
            "dart_note": {"data": ["Heart rate: 135 bpm"]},
            "ehr_flowsheet": _chart_response()["discrete_flowsheet"],
        },
    )
    def test_roster_matching_qr_anchors_with_camera_method(self, _run_tier2_mock):
        anchor = PatientContextAnchor()
        pipeline = VisualChartPipeline(
            qr_detector=lambda _: "MRN48291",
            vlm_extractor=_extractor_with_header("MRN48291"),
        )
        try:
            job_id = pipeline.submit_visual_chart_async(_image_bytes(), anchor_session=anchor)
            result = self.wait_for_job(pipeline, job_id)
        finally:
            pipeline.shutdown()

        self.assertEqual(result["status"], "READY_FOR_REVIEW")
        self.assertEqual(result["anchor_method"], "CAMERA_QR_SCAN")
        self.assertEqual(result["tier1_handoff"]["source_modality"], "VISUAL_CHART")
        self.assertEqual(result["tier1_handoff"]["patient_id"], "MRN48291")
        self.assertIn("Chart header MRN: MRN48291", result["tier1_handoff"]["raw_clinical_text"])
        _run_tier2_mock.assert_called_once()

    def test_vlm_header_mismatch_halts_tier2(self):
        anchor = PatientContextAnchor()
        anchor.process_input(selected_patient_id="Bed 1")
        pipeline = VisualChartPipeline(
            qr_detector=lambda _: None,
            vlm_extractor=_extractor_with_header("MRN48292"),
        )
        try:
            job_id = pipeline.submit_visual_chart_async(
                _image_bytes(),
                anchor_session=anchor,
            )
            result = self.wait_for_job(pipeline, job_id)
        finally:
            pipeline.shutdown()

        self.assertEqual(result["status"], "CONTEXT_MISMATCH_ALERT")
        self.assertEqual(result["active_patient_id"], "MRN48291")
        self.assertEqual(result["detected_patient_id"], "MRN48292")

    @patch("tier1_perception.visual_chart_pipeline._run_tier2")
    def test_expired_active_context_during_vlm_returns_pending_anchor(self, run_tier2):
        anchor = PatientContextAnchor()
        anchor.process_input(selected_patient_id="Bed 1")

        def expire_context(image, **options):
            if not image or "mock_vlm_response" not in options:
                raise AssertionError("visual worker must pass image data and the mock fallback")
            anchor.last_activity_timestamp = 0.0
            return _chart_response(header_mrn=None)

        pipeline = VisualChartPipeline(
            qr_detector=lambda _: None,
            vlm_extractor=expire_context,
        )
        try:
            job_id = pipeline.submit_visual_chart_async(
                _image_bytes(),
                anchor_session=anchor,
            )
            result = self.wait_for_job(pipeline, job_id)
        finally:
            pipeline.shutdown()

        self.assertEqual(result["status"], "PENDING_ANCHOR")
        self.assertIsNone(anchor.active_patient_id)
        run_tier2.assert_not_called()

    @patch(
        "tier1_perception.visual_chart_pipeline._run_tier2",
        return_value={
            "redaction": {},
            "dart_note": {"data": []},
            "ehr_flowsheet": {},
        },
    )
    def test_unanchored_chart_is_extracted_and_can_be_resumed(self, _run_tier2_mock):
        anchor = PatientContextAnchor()
        completion_callback = Mock(return_value={"pipeline_status": "SUCCESS"})
        pipeline = VisualChartPipeline(
            qr_detector=lambda _: None,
            vlm_extractor=_extractor_with_header(None),
        )
        try:
            pending_id = pipeline.submit_visual_chart_async(
                _image_bytes(),
                anchor_session=anchor,
            )
            pending = self.wait_for_job(pipeline, pending_id)
            self.assertEqual(pending["status"], "PENDING_ANCHOR")
            self.assertEqual(pending["visual_extraction"]["chart_type"], "VITAL_MONITOR")

            resumed_id = pipeline.resume_pending_visual_job(
                pending_id,
                "Bed 1",
                anchor_session=anchor,
                completion_callback=completion_callback,
            )
            resumed = self.wait_for_job(pipeline, resumed_id)
        finally:
            pipeline.shutdown()

        self.assertEqual(resumed["status"], "READY_FOR_REVIEW")
        self.assertEqual(resumed["tier1_handoff"]["patient_id"], "MRN48291")
        self.assertEqual(resumed["tier1_handoff"]["anchor_method"], "ROSTER_TAP")
        self.assertEqual(
            resumed["downstream_pipeline"]["pipeline_status"],
            "SUCCESS",
        )
        completion_callback.assert_called_once()
        _run_tier2_mock.assert_called_once()

    @patch("tier2_nlp.redaction_pipeline.run_redaction")
    @patch("tier2_nlp.dart_pipeline.format_to_dart_schema")
    def test_tier2_receives_visual_handoff_and_flowsheet_values(
        self,
        format_dart,
        run_redaction,
    ):
        run_redaction.return_value = {"scrubbed_text": "HR 135", "entities_detected": []}
        format_dart.return_value = {
            "data": [],
            "action": [],
            "response": [],
            "teaching": [],
            "confidence_score": 0.96,
            "requires_manual_flag": False,
        }
        extraction = _chart_response()
        handoff = {
            "patient_id": "MRN48291",
            "source_modality": "VISUAL_CHART",
            "anchor_method": "CAMERA_QR_SCAN",
            "raw_clinical_text": "Heart rate: 135 bpm.",
            "timestamp": "2026-12-01T00:00:00+00:00",
            "offline_queued": False,
        }

        result = _run_tier2(extraction, handoff)

        run_redaction.assert_called_once_with(handoff)
        format_dart.assert_called_once()
        self.assertIn("Heart rate: 135 bpm", result["dart_note"]["data"])
        self.assertEqual(result["ehr_flowsheet"], extraction["discrete_flowsheet"])
        self.assertTrue(result["dart_note"]["requires_manual_flag"] is False)
        self.assertEqual(result["dart_note"]["confidence_badge"], "GREEN")
        self.assertEqual(result["dart_note"]["confidence_color"], "Green")
        self.assertEqual(
            result["dart_note"]["flowsheet_vitals"]["heart_rate_bpm"],
            extraction["discrete_flowsheet"]["heart_rate_bpm"],
        )

    def test_low_confidence_fields_force_manual_review(self):
        extraction = _chart_response()
        extraction["field_confidence"] = 0.6
        extraction["low_confidence_fields"] = ["spo2_percent"]
        handoff = {
            "patient_id": "MRN48291",
            "source_modality": "VISUAL_CHART",
            "anchor_method": "CAMERA_QR_SCAN",
            "raw_clinical_text": "HR 135.",
            "timestamp": "2026-12-01T00:00:00+00:00",
            "offline_queued": False,
        }
        with patch("tier2_nlp.redaction_pipeline.run_redaction", return_value={"scrubbed_text": "HR 135"}):
            with patch(
                "tier2_nlp.dart_pipeline.format_to_dart_schema",
                return_value={
                    "data": [],
                    "action": [],
                    "response": [],
                    "teaching": [],
                    "confidence_score": 0.96,
                    "requires_manual_flag": False,
                },
            ) as format_dart:
                result = _run_tier2(extraction, handoff)

        self.assertTrue(format_dart.call_args.kwargs["force_low_confidence"])
        self.assertEqual(result["dart_note"]["confidence_score"], 0.6)
        self.assertTrue(result["dart_note"]["requires_manual_flag"])
        self.assertEqual(result["dart_note"]["confidence_badge"], "RED")

    def test_visual_redaction_removes_chart_mrn_and_patient_name(self):
        from tier2_nlp.redaction_pipeline import run_redaction

        raw_text = "Patient Jonathan Harker, MRN48291. SpO2 89%."
        handoff = {
            "patient_id": "MRN48291",
            "source_modality": "VISUAL_CHART",
            "anchor_method": "CAMERA_QR_SCAN",
            "raw_clinical_text": raw_text,
            "timestamp": "2026-12-01T00:00:00+00:00",
            "offline_queued": False,
        }

        redactor = Mock()
        redactor.redact_text.return_value = {
            "redacted_text": raw_text,
            "entities_masked": [],
            "phi_detected_count": 0,
        }
        with patch(
            "tier2_nlp.redaction_pipeline.get_default_redactor",
            return_value=redactor,
        ):
            result = run_redaction(handoff)

        self.assertIn("SpO2 89%", result["scrubbed_text"])
        redactor.redact_text.assert_called_once_with(
            raw_text,
            excluded_tokens={"spo2", "hr", "bp", "rr", "iv"},
        )
        self.assertEqual(result["patient_id"], "MRN48291")
        self.assertEqual(result["patient_name_pre_redact"], "")

    @patch(
        "tier1_perception.visual_chart_pipeline._run_tier2",
        return_value={
            "redaction": {},
            "dart_note": {"data": []},
            "ehr_flowsheet": _chart_response()["discrete_flowsheet"],
        },
    )
    def test_master_pipeline_exposes_submit_and_poll_helpers(self, _run_tier2_mock):
        from main.ana_master_pipeline import (
            get_visual_chart_job,
            submit_visual_chart_job,
        )

        with patch(
            "tier1_perception.visual_chart_pipeline.requests.post",
            side_effect=requests.ConnectionError("test mode"),
        ):
            submission = submit_visual_chart_job(
                _image_bytes(),
                selected_patient_id="Bed 1",
                mock_vlm_response=_chart_response(),
            )
            job_id = submission["job_id"]
            result = get_visual_chart_job(job_id)
            deadline = time.monotonic() + 5
            while result["status"] == "PROCESSING" and time.monotonic() < deadline:
                time.sleep(0.01)
                result = get_visual_chart_job(job_id)

        self.assertEqual(result["status"], "READY_FOR_REVIEW")
        self.assertEqual(result["tier1_handoff"]["source_modality"], "VISUAL_CHART")
        _run_tier2_mock.assert_called_once()


if __name__ == "__main__":
    unittest.main()
