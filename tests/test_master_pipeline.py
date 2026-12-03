"""
Integration Tests for Ambient Nursing Ally (ANA) Master Pipeline
"""

import unittest
from unittest.mock import patch
from main.ana_master_pipeline import (
    approve_hitl_submission,
    build_ana_master_graph,
    process_offline_edge_payload,
    reject_hitl_submission,
    run_ana_master_pipeline,
    ANAPipelineState
)
from langgraph.checkpoint.memory import MemorySaver
from tier1_perception.audio_pipeline import PatientContextAnchor

class TestMasterPipeline(unittest.TestCase):
    def test_unanchored_input_stops_before_tier2(self):
        state = run_ana_master_pipeline(audio_file_path="")
        self.assertEqual(state["pipeline_status"], "IGNORED_OR_UNANCHORED")
        self.assertEqual(state["dart_note"], {})
        self.assertEqual(state["patient_context_anchor"]["status"], "UNANCHORED")
        self.assertEqual(
            set(state["tier1_handoff"]),
            {
                "patient_id",
                "source_modality",
                "anchor_method",
                "raw_clinical_text",
                "timestamp",
                "offline_queued",
            },
        )

    def test_vague_text_with_active_anchor_stops_before_tier2(self):
        state = run_ana_master_pipeline(
            input_mode="text",
            patient_context_session=PatientContextAnchor(),
            selected_patient_id="Bed 1",
            manual_transcript="Hi.",
        )
        self.assertEqual(state["pipeline_status"], "IGNORED_OR_UNANCHORED")
        self.assertEqual(state["dart_note"], {})

    def test_end_to_end_success_pass(self):
        with patch("main.ana_master_pipeline.node_tier3_hybrid_rag") as tier3, patch(
            "main.ana_master_pipeline.node_tier4_agentic_mcp"
        ) as tier4, patch(
            "main.ana_master_pipeline.node_tier5_blockchain_ledger"
        ) as tier5:
            state = run_ana_master_pipeline(
                audio_file_path="datasets/mock_audio.mp3",
                simulate_rejection=False,
                force_low_confidence=False
            )
        tier3.assert_not_called()
        tier4.assert_not_called()
        tier5.assert_not_called()
        self.assertEqual(state["pipeline_status"], "PENDING_HITL_APPROVAL")
        self.assertFalse(state["hitl_approved"])
        self.assertEqual(state["clinical_chunks"], [])
        self.assertIsNone(state["fhir_patient_record"])
        self.assertEqual(state["ledger_tx_id"], "")

        edited_payload = dict(state["dart_note"])
        edited_payload["data"] = list(state["dart_note"]["data"])
        edited_payload["data"][0] = {
            **edited_payload["data"][0],
            "text": "Nurse-reviewed clinical finding.",
        }
        state = approve_hitl_submission(
            state["shift_session_id"],
            edited_payload,
        )
        self.assertEqual(state["pipeline_status"], "SUCCESS")
        self.assertTrue(state["hitl_approved"])
        self.assertIsNotNone(state["ledger_tx_id"])
        self.assertEqual(len(state["document_hash"]), 64)
        self.assertTrue(len(state["dart_note"]["data"]) > 0)
        self.assertTrue(len(state["dart_note"]["action"]) > 0)
        self.assertEqual(
            state["dart_note"]["data"][0]["text"],
            "Nurse-reviewed clinical finding.",
        )

    def test_cascading_error_isolation_checkpoint_rejection(self):
        state = run_ana_master_pipeline(
            audio_file_path="datasets/mock_audio.mp3",
            simulate_rejection=True,
            force_low_confidence=True
        )
        self.assertEqual(state["pipeline_status"], "ISOLATED_QUARANTINED")
        self.assertFalse(state["hitl_approved"])
        self.assertEqual(state["clinical_chunks"], [])
        self.assertIsNone(state["fhir_patient_record"])
        self.assertEqual(state["ledger_tx_id"], "")

    def test_reject_hitl_submission_quarantines_pending_draft(self):
        state = run_ana_master_pipeline(
            input_mode="text",
            patient_context_session=PatientContextAnchor(),
            selected_patient_id="Bed 1",
            manual_transcript="Patient reports chest pain.",
        )
        self.assertEqual(state["pipeline_status"], "PENDING_HITL_APPROVAL")

        rejected = reject_hitl_submission(state["shift_session_id"])

        self.assertEqual(rejected["pipeline_status"], "ISOLATED_QUARANTINED")
        self.assertFalse(rejected["hitl_approved"])
        self.assertEqual(rejected["clinical_chunks"], [])
        self.assertIsNone(rejected["fhir_patient_record"])
        self.assertEqual(rejected["ledger_tx_id"], "")

    @patch("main.ana_master_pipeline.run_ana_master_pipeline")
    def test_queued_text_replay_is_bound_to_capture_patient(self, run_pipeline):
        run_pipeline.return_value = {
            "pipeline_status": "SUCCESS",
            "ledger_tx_id": "tx_demo",
            "patient_id": "MRN48292",
        }

        with self.assertRaisesRegex(RuntimeError, "capture-time patient binding"):
            process_offline_edge_payload(
                b"Blood pressure 120/80.",
                {
                    "patient_id": "MRN48291",
                    "anchor_method": "ROSTER_TAP",
                    "modality": "TEXT",
                    "metadata": {"staff_name": "Nurse Example"},
                },
            )

        self.assertEqual(run_pipeline.call_args.kwargs["selected_patient_id"], "MRN48291")
        self.assertEqual(
            run_pipeline.call_args.kwargs["patient_context_session"].active_patient_id,
            "MRN48291",
        )

    @patch("main.ana_master_pipeline.run_ana_master_pipeline")
    @patch("tier1_perception.visual_chart_pipeline.get_visual_chart_job")
    @patch("tier1_perception.visual_chart_pipeline.submit_visual_chart_async")
    def test_queued_visual_replay_runs_tier5_with_captured_patient(
        self,
        submit_visual,
        get_visual,
        run_pipeline,
    ):
        run_pipeline.return_value = {
            "pipeline_status": "SUCCESS",
            "ledger_tx_id": "tx_visual",
            "patient_id": "MRN48291",
        }
        visual_handoff = {
            "patient_id": "MRN48291",
            "raw_clinical_text": "Heart rate 135 bpm.",
        }
        visual_job = {}

        def submit_chart(*_args, completion_callback, **_kwargs):
            downstream = completion_callback(
                {"status": "READY_FOR_REVIEW", "tier1_handoff": visual_handoff}
            )
            visual_job.update(
                {
                    "status": "READY_FOR_REVIEW",
                    "downstream_pipeline": downstream,
                }
            )
            return "visual-job"

        submit_visual.side_effect = submit_chart
        get_visual.return_value = visual_job

        transaction_id = process_offline_edge_payload(
            b"\x89PNG synthetic chart",
            {
                "patient_id": "MRN48291",
                "anchor_method": "CAMERA_QR_SCAN",
                "modality": "VISUAL_CHART",
                "metadata": {"staff_name": "Nurse Example"},
            },
        )

        self.assertEqual(transaction_id, "tx_visual")
        self.assertEqual(run_pipeline.call_args.kwargs["selected_patient_id"], "MRN48291")
        self.assertEqual(run_pipeline.call_args.kwargs["staff_name"], "Nurse Example")

if __name__ == "__main__":
    unittest.main()
