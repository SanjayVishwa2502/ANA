"""Tests for unified Tier 1 multimodal ingestion and encrypted buffering."""

import asyncio
import tempfile
import unittest
import wave
import sys
from types import ModuleType, SimpleNamespace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import requests
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from tier1_perception.audio_pipeline import PatientContextAnchor
from tier1_perception.offline_edge_buffer import OfflineEdgeBuffer
from tier1_perception.tier1_ingestion import (
    Tier1IngestionController,
    load_audio_resilient,
    segment_speech_silero,
)


class TestTier1Ingestion(unittest.TestCase):
    def setUp(self):
        self.audio = np.ones(1600, dtype=np.float32) * 0.1
        self.loader = lambda _: (self.audio, 16_000)
        self.segmenter = lambda samples: (samples, [{"start": 0, "end": len(samples)}])
        self.transcriber = lambda _: "Bed 1 Jonathan Harker, blood pressure 120/80."

    def test_audio_path_anchors_from_spoken_bed_and_emits_common_schema(self):
        controller = Tier1IngestionController(
            audio_loader=self.loader,
            vad_segmenter=self.segmenter,
            transcriber=self.transcriber,
        )

        result = controller.ingest_audio("spoken.wav", current_time=10)

        self.assertEqual(result["status"], "READY")
        self.assertEqual(result["handoff"]["patient_id"], "MRN48291")
        self.assertEqual(result["handoff"]["source_modality"], "AUDIO")
        self.assertEqual(result["handoff"]["anchor_method"], "VOICE_TRIGGER")
        self.assertEqual(
            result["handoff"]["raw_clinical_text"],
            "blood pressure 120/80.",
        )
        self.assertEqual(
            set(result["handoff"]),
            {
                "patient_id",
                "source_modality",
                "anchor_method",
                "raw_clinical_text",
                "timestamp",
                "offline_queued",
            },
        )

    def test_typed_multiline_uses_active_anchor_without_audio_compute(self):
        def unexpected_audio_call(_):
            raise AssertionError("Text input must not invoke audio loading.")

        controller = Tier1IngestionController(
            audio_loader=unexpected_audio_call,
            transcriber=lambda _: (_ for _ in ()).throw(
                AssertionError("Text input must not invoke transcription.")
            ),
        )
        controller.anchor_session.process_input(
            selected_patient_id="Bed 1",
            current_time=10,
        )
        pasted_note = "Shift handover:\nAssessment: stable.\nBP 120/80; continue monitoring."

        result = controller.ingest_text(pasted_note, current_time=20)

        self.assertEqual(result["status"], "READY")
        self.assertEqual(result["handoff"]["source_modality"], "TEXT")
        self.assertEqual(result["handoff"]["anchor_method"], "ACTIVE_SESSION")
        self.assertEqual(result["handoff"]["raw_clinical_text"], pasted_note)

    def test_typed_mrn_header_anchors_and_only_removes_anchor_prefix(self):
        controller = Tier1IngestionController()
        pasted_note = "MRN: 48291\nShift handover:\nBP 120/80; patient reports mild pain."

        result = controller.ingest_text(pasted_note, current_time=10)

        self.assertEqual(result["handoff"]["patient_id"], "MRN48291")
        self.assertEqual(result["handoff"]["anchor_method"], "VOICE_TRIGGER")
        self.assertEqual(
            result["handoff"]["raw_clinical_text"],
            "\nShift handover:\nBP 120/80; patient reports mild pain.",
        )

    def test_unanchored_and_chatter_are_ignored_without_clinical_content(self):
        controller = Tier1IngestionController()
        result = controller.ingest_text("Hi.", current_time=10)

        self.assertEqual(result["status"], "IGNORED_OR_UNANCHORED")
        self.assertIsNone(result["handoff"]["patient_id"])
        self.assertEqual(result["handoff"]["raw_clinical_text"], "Hi.")

    def test_vague_text_does_not_refresh_active_session(self):
        anchor = PatientContextAnchor()
        controller = Tier1IngestionController(anchor_session=anchor)
        controller.ingest_text(
            "Assessment: stable.",
            selected_patient_id="Bed 1",
            current_time=10,
        )

        controller.ingest_text("Wait a second.", current_time=100)
        self.assertEqual(anchor.last_activity_timestamp, 10)

    def test_offline_audio_is_encrypted_and_flush_keeps_capture_time_patient(self):
        with tempfile.TemporaryDirectory() as directory:
            edge_buffer = OfflineEdgeBuffer(
                Path(directory) / "offline_cache",
                key=AESGCM.generate_key(bit_length=256),
            )
            delivered = []

            def pipeline_callback(payload, metadata):
                delivered.append((payload, metadata))
                return {"tx_id": "tx_demo"}

            controller = Tier1IngestionController(
                anchor_session=PatientContextAnchor(),
                audio_loader=self.loader,
                vad_segmenter=self.segmenter,
                transcriber=Mock(side_effect=AssertionError("Offline audio must not be transcribed.")),
                edge_buffer=edge_buffer,
                edge_pipeline_callback=pipeline_callback,
            )

            queued = controller.ingest_audio(
                "offline.wav",
                selected_patient_id="Bed 1",
                is_online=False,
                current_time=10,
                staff_name="Nurse Example",
            )
            entry = next((Path(directory) / "offline_cache").glob("*.enc"))
            encrypted_contents = entry.read_bytes()
            self.assertNotIn(b"MRN48291", encrypted_contents)
            self.assertNotIn(b"blood pressure", encrypted_contents)
            self.assertTrue(queued["handoff"]["offline_queued"])
            self.assertEqual(queued["status"], "OFFLINE_QUEUED")

            online = controller.ingest_text(
                "Assessment: stable.",
                selected_patient_id="Bed 2",
                is_online=True,
                current_time=20,
            )
            self.assertEqual(online["edge_flushed_count"], 1)
            self.assertEqual(edge_buffer.pending_count(), 0)
            self.assertEqual(delivered[0][1]["patient_id"], "MRN48291")
            self.assertEqual(delivered[0][1]["metadata"]["staff_name"], "Nurse Example")
            self.assertEqual(
                delivered[0][1]["anchor_method"],
                "ROSTER_TAP",
            )
            self.assertFalse(entry.exists())

    def test_offline_visual_batch_keeps_capture_order_and_patient(self):
        with tempfile.TemporaryDirectory() as directory:
            edge_buffer = OfflineEdgeBuffer(
                Path(directory) / "offline_cache",
                key=AESGCM.generate_key(bit_length=256),
            )
            controller = Tier1IngestionController(
                edge_buffer=edge_buffer,
                edge_pipeline_callback=lambda *_: "tx_demo",
            )

            result = controller.submit_visual_chart_async(
                [b"\x89PNG first chart", b"\x89PNG second chart"],
                selected_patient_id="Bed 1",
                is_online=False,
            )

            self.assertEqual(result["status"], "QUEUED_OFFLINE")
            rows = edge_buffer.get_queue_rows()
            self.assertEqual(
                [row["metadata"]["capture_index"] for row in rows],
                [0, 1],
            )
            self.assertEqual(
                [row["patient_id"] for row in rows],
                ["MRN48291", "MRN48291"],
            )
            self.assertLess(
                rows[0]["capture_timestamp_utc"],
                rows[1]["capture_timestamp_utc"],
            )

    def test_expired_patient_context_is_cleared(self):
        controller = Tier1IngestionController(anchor_session=PatientContextAnchor())
        controller.ingest_text(
            "Assessment: stable.",
            selected_patient_id="Bed 1",
            current_time=10,
        )

        expired = controller.ingest_text("BP 120/80.", current_time=191)

        self.assertEqual(expired["status"], "IGNORED_OR_UNANCHORED")
        self.assertTrue(expired["patient_context_anchor"]["session_expired"])
        self.assertIsNone(expired["handoff"]["patient_id"])

    def test_visual_chart_path_is_submitted_as_async_job(self):
        from io import BytesIO
        import time
        from PIL import Image
        from tier1_perception.visual_chart_pipeline import mock_vlm_response

        image_buffer = BytesIO()
        Image.new("RGB", (240, 160), "white").save(image_buffer, format="PNG")
        controller = Tier1IngestionController()
        with patch(
            "tier1_perception.visual_chart_pipeline.requests.post",
            side_effect=requests.ConnectionError("test mode"),
        ):
            with patch(
                "tier1_perception.visual_chart_pipeline._run_tier2",
                return_value={
                    "redaction": {},
                    "dart_note": {"data": []},
                    "ehr_flowsheet": {},
                },
            ):
                result = asyncio.run(
                    controller.ingest_visual_chart_stub(
                        [image_buffer.getvalue()],
                        mock_vlm_response=mock_vlm_response,
                    )
                )
                self.assertEqual(result["status"], "PROCESSING")
                self.assertEqual(result["queued_count"], 1)
                self.assertTrue(result["inference_enabled"])
                job = controller.get_visual_chart_job(result["job_id"])
                deadline = time.monotonic() + 5
                while job["status"] == "PROCESSING" and time.monotonic() < deadline:
                    time.sleep(0.01)
                    job = controller.get_visual_chart_job(result["job_id"])

        self.assertEqual(job["status"], "READY_FOR_REVIEW")
        self.assertEqual(job["tier1_handoff"]["source_modality"], "VISUAL_CHART")

    def test_audio_loader_resamples_wav_and_falls_back_to_scipy(self):
        with tempfile.TemporaryDirectory() as directory:
            wav_path = Path(directory) / "test.wav"
            samples = (np.sin(np.arange(800) * 0.05) * 32767).astype(np.int16)
            with wave.open(str(wav_path), "wb") as audio_file:
                audio_file.setnchannels(1)
                audio_file.setsampwidth(2)
                audio_file.setframerate(8_000)
                audio_file.writeframes(samples.tobytes())

            with patch("soundfile.read", side_effect=RuntimeError("forced decoder failure")):
                audio, sample_rate = load_audio_resilient(wav_path)

        self.assertEqual(sample_rate, 16_000)
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(audio.size, 1600)
        self.assertTrue(np.isfinite(audio).all())

    def test_audio_loader_uses_torchaudio_after_mp3_soundfile_failure(self):
        import torch

        fake_torchaudio = ModuleType("torchaudio")
        fake_torchaudio.load = lambda _: (
            torch.ones((1, 1600), dtype=torch.float32) * 0.1,
            16_000,
        )
        with tempfile.TemporaryDirectory() as directory:
            mp3_path = Path(directory) / "mock.mp3"
            mp3_path.write_bytes(b"synthetic mp3 placeholder")
            with patch("soundfile.read", side_effect=RuntimeError("unsupported MP3")):
                with patch.dict(sys.modules, {"torchaudio": fake_torchaudio}):
                    audio, sample_rate = load_audio_resilient(mp3_path)

        self.assertEqual(sample_rate, 16_000)
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(audio.size, 1600)

    def test_silero_configuration_tolerates_short_pauses(self):
        fake_torch = SimpleNamespace(from_numpy=lambda samples: samples)
        get_timestamps = Mock(return_value=[{"start": 80, "end": 800}])
        functions = (get_timestamps,)
        with patch("tier1_perception.tier1_ingestion._load_silero_vad", return_value=(object(), functions)):
            with patch.dict(sys.modules, {"torch": fake_torch}):
                samples, timestamps = segment_speech_silero(np.ones(1600, dtype=np.float32))

        self.assertEqual(timestamps, [{"start": 80, "end": 800}])
        self.assertEqual(samples.size, 720)
        self.assertEqual(get_timestamps.call_args.kwargs["min_silence_duration_ms"], 100)


if __name__ == "__main__":
    unittest.main()
