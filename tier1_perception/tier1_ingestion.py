"""Unified Tier 1 audio and typed-text ingestion for the ANA pipeline."""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import threading
import uuid
import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, TypedDict, Union

import numpy as np

from tier1_perception.audio_pipeline import (
    PatientContextAnchor,
    UNANCHORED_MESSAGE,
)
from tier1_handoff import Tier1Handoff
from tier1_perception.offline_edge_buffer import OfflineEdgeBuffer

AudioArray = np.ndarray
AudioLoader = Callable[[Union[str, os.PathLike[str]]], tuple[AudioArray, int]]
VadSegmenter = Callable[[AudioArray], tuple[AudioArray, List[Dict[str, int]]]]
Transcriber = Callable[[AudioArray], str]
EdgePipelineCallback = Callable[[bytes, Dict[str, Any]], Any]

VisualInput = Union[str, bytes, os.PathLike[str]]


_AUDIO_SAMPLE_RATE = 16_000
_VAD_MODEL: Any = None
_VAD_FUNCTIONS: Any = None
_VAD_LOCK = threading.Lock()

_CLINICAL_SIGNAL = re.compile(
    r"\b(?:"
    r"assessment|alert|administer(?:ed|ing)?|bp|blood pressure|breath|"
    r"chest pain|cough|dose|dressing|fall|fever|heart rate|hr|intake|"
    r"medication|mg|ml|monitor(?:ed|ing)?|nausea|oxygen|pain|patient|"
    r"pulse|respiratory|spo2|stable|temperature|temp|urine|vital signs|"
    r"wound"
    r")\b|"
    r"\b\d+(?:\.\d+)?\s*(?:mmhg|bpm|%|mg|mcg|ml|l|°c|°f)\b|"
    r"\b\d{2,3}\s*/\s*\d{2,3}\b",
    re.IGNORECASE,
)
_NON_CLINICAL_PHRASES = {
    "hi",
    "hello",
    "hey",
    "wait",
    "wait a second",
    "one second",
    "hold on",
    "thank you",
    "thanks",
}


class Tier1IngestionResult(TypedDict):
    status: str
    message: str
    handoff: Tier1Handoff
    patient_context_anchor: Dict[str, Any]
    raw_transcript: str
    verbal_corrections: List[Dict[str, str]]
    speech_timestamps: List[Dict[str, int]]
    edge_flushed_count: int
    edge_queue_id: Optional[str]


def _normalize_audio(samples: Any) -> AudioArray:
    if hasattr(samples, "detach"):
        samples = samples.detach().cpu().numpy()
    audio = np.asarray(samples)
    if audio.ndim == 2:
        audio = audio.mean(axis=1 if audio.shape[0] > audio.shape[1] else 0)
    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("Audio must contain at least one mono or multi-channel sample.")
    if np.issubdtype(audio.dtype, np.integer):
        limits = np.iinfo(audio.dtype)
        if limits.min < 0:
            scale = float(max(abs(limits.min), limits.max))
            audio = audio.astype(np.float32) / scale
        else:
            midpoint = (limits.max + 1) / 2.0
            audio = (audio.astype(np.float32) - midpoint) / midpoint
    else:
        audio = audio.astype(np.float32, copy=False)
    if not np.isfinite(audio).all():
        raise ValueError("Audio contains NaN or infinite samples.")
    return np.clip(audio, -1.0, 1.0).astype(np.float32, copy=False)


def _resample_audio(samples: AudioArray, source_rate: int) -> AudioArray:
    if source_rate <= 0:
        raise ValueError("Audio sample rate must be positive.")
    audio = _normalize_audio(samples)
    if source_rate == _AUDIO_SAMPLE_RATE:
        return audio

    try:
        from math import gcd
        from scipy.signal import resample_poly

        divisor = gcd(source_rate, _AUDIO_SAMPLE_RATE)
        return _normalize_audio(
            resample_poly(
                audio,
                _AUDIO_SAMPLE_RATE // divisor,
                source_rate // divisor,
            )
        )
    except ImportError:
        try:
            import torch
            import torchaudio.functional

            resampled = torchaudio.functional.resample(
                torch.from_numpy(audio),
                source_rate,
                _AUDIO_SAMPLE_RATE,
            )
            return _normalize_audio(resampled)
        except ImportError:
            new_length = max(1, round(audio.size * _AUDIO_SAMPLE_RATE / source_rate))
            old_positions = np.arange(audio.size, dtype=np.float64)
            new_positions = np.linspace(0, audio.size - 1, new_length)
            return np.interp(new_positions, old_positions, audio).astype(np.float32)


def load_audio_resilient(path: Union[str, os.PathLike[str]]) -> tuple[AudioArray, int]:
    """Load WAV/MP3 audio through soundfile, scipy, torchaudio, then ffmpeg."""
    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    failures: List[str] = []
    try:
        import soundfile as sf

        samples, sample_rate = sf.read(
            str(audio_path),
            dtype="float32",
            always_2d=True,
        )
        return _resample_audio(samples, int(sample_rate)), _AUDIO_SAMPLE_RATE
    except Exception as error:
        failures.append(f"soundfile: {error}")

    if audio_path.suffix.lower() == ".wav":
        try:
            from scipy.io import wavfile

            sample_rate, samples = wavfile.read(str(audio_path))
            return _resample_audio(samples, int(sample_rate)), _AUDIO_SAMPLE_RATE
        except Exception as error:
            failures.append(f"scipy.io.wavfile: {error}")

    try:
        import torchaudio

        samples, sample_rate = torchaudio.load(str(audio_path))
        samples = samples.mean(dim=0)
        return _resample_audio(samples, int(sample_rate)), _AUDIO_SAMPLE_RATE
    except Exception as error:
        failures.append(f"torchaudio: {error}")

    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        try:
            decoded = subprocess.run(
                [
                    ffmpeg_path,
                    "-v",
                    "error",
                    "-i",
                    str(audio_path),
                    "-f",
                    "f32le",
                    "-acodec",
                    "pcm_f32le",
                    "-ac",
                    "1",
                    "-ar",
                    str(_AUDIO_SAMPLE_RATE),
                    "-",
                ],
                check=True,
                capture_output=True,
                timeout=60,
            )
            samples = np.frombuffer(decoded.stdout, dtype="<f4").copy()
            return _normalize_audio(samples), _AUDIO_SAMPLE_RATE
        except Exception as error:
            failures.append(f"ffmpeg: {error}")
    else:
        failures.append("ffmpeg: executable not found")

    detail = "; ".join(failures)
    raise RuntimeError(f"Unable to decode audio file {audio_path}: {detail}")


def _load_silero_vad() -> tuple[Any, Any]:
    global _VAD_MODEL, _VAD_FUNCTIONS
    with _VAD_LOCK:
        if _VAD_MODEL is None or _VAD_FUNCTIONS is None:
            import torch

            _VAD_MODEL, _VAD_FUNCTIONS = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                trust_repo=True,
            )
        return _VAD_MODEL, _VAD_FUNCTIONS


def segment_speech_silero(samples: AudioArray) -> tuple[AudioArray, List[Dict[str, int]]]:
    """Run Silero on normalized 16 kHz mono samples with short-pause tolerance."""
    import torch

    audio = _normalize_audio(samples)
    if audio.size < int(_AUDIO_SAMPLE_RATE * 0.04):
        return audio, []

    model, functions = _load_silero_vad()
    get_speech_timestamps = functions[0]
    timestamps = get_speech_timestamps(
        torch.from_numpy(audio),
        model,
        sampling_rate=_AUDIO_SAMPLE_RATE,
        threshold=0.35,
        min_speech_duration_ms=60,
        min_silence_duration_ms=100,
        speech_pad_ms=120,
    )
    normalized_timestamps = [
        {"start": int(item["start"]), "end": int(item["end"])}
        for item in timestamps
    ]
    chunks = [
        audio[item["start"]:item["end"]]
        for item in normalized_timestamps
        if item["end"] > item["start"]
    ]
    if not chunks:
        return audio, []
    return np.concatenate(chunks).astype(np.float32, copy=False), normalized_timestamps


def transcribe_audio_samples(samples: AudioArray, model_size: str = "base") -> str:
    """Transcribe normalized 16 kHz audio samples with Whisper."""
    from tier1_perception.inference_gate import GPU_INFERENCE_LOCK

    import whisper

    with GPU_INFERENCE_LOCK:
        model = whisper.load_model(model_size)
        result = model.transcribe(_normalize_audio(samples), fp16=False)
    return str(result.get("text", "")).strip()


def _has_clinical_signal(text: str) -> bool:
    normalized = re.sub(r"[\s.!?,;:]+", " ", text).strip().casefold()
    if not normalized:
        return False
    if normalized in _NON_CLINICAL_PHRASES:
        return False
    return bool(_CLINICAL_SIGNAL.search(text))


def _encode_segmented_wav(samples: AudioArray) -> bytes:
    audio = _normalize_audio(samples)
    pcm16 = (audio * 32767.0).astype("<i2", copy=False)
    output = io.BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(_AUDIO_SAMPLE_RATE)
        wav_file.writeframes(pcm16.tobytes())
    return output.getvalue()


class Tier1IngestionController:
    """Unify modality-specific capture and emit the shared Tier 2 handoff."""

    def __init__(
        self,
        anchor_session: Optional[PatientContextAnchor] = None,
        *,
        audio_loader: AudioLoader = load_audio_resilient,
        vad_segmenter: VadSegmenter = segment_speech_silero,
        transcriber: Transcriber = transcribe_audio_samples,
        edge_buffer: Optional[OfflineEdgeBuffer] = None,
        edge_pipeline_callback: Optional[EdgePipelineCallback] = None,
    ) -> None:
        self.anchor_session = anchor_session or PatientContextAnchor()
        self.audio_loader = audio_loader
        self.vad_segmenter = vad_segmenter
        self.transcriber = transcriber
        self.edge_buffer = edge_buffer
        self.edge_pipeline_callback = edge_pipeline_callback

    @staticmethod
    def _timestamp(value: Optional[float]) -> tuple[float, str]:
        current = datetime.now(timezone.utc).timestamp() if value is None else float(value)
        return current, datetime.fromtimestamp(current, timezone.utc).isoformat()

    def _network_is_online(self, override_status: Optional[bool]) -> bool:
        if self.edge_buffer is None:
            if override_status is False:
                raise RuntimeError("Offline capture requires an OfflineEdgeBuffer.")
            return True
        return self.edge_buffer.check_network_online(override_status)

    def _flush_pending(self) -> int:
        if self.edge_buffer is None or self.edge_buffer.pending_count() == 0:
            return 0
        if self.edge_pipeline_callback is None:
            raise RuntimeError(
                "Queued edge payloads exist, but no Tier 2-to-Tier 5 callback is configured."
            )
        result = self.edge_buffer.flush_queue(
            self.edge_pipeline_callback,
            override_status=True,
        )
        return int(result["flushed_count"])

    def _queue_anchor_method(
        self,
        anchor: Dict[str, Any],
        *,
        visual_chart: bool = False,
    ) -> str:
        method = anchor.get("anchor_method")
        if method == "ACTIVE_SESSION":
            method = self.anchor_session.anchor_method
        if visual_chart and method == "QR_SCAN":
            method = "CAMERA_QR_SCAN"
        if method not in {
            "ROSTER_TAP",
            "QR_SCAN",
            "VOICE_TRIGGER",
            "CAMERA_QR_SCAN",
        }:
            raise ValueError(
                "Offline capture requires a roster, barcode/QR, or voice-trigger patient anchor."
            )
        return method

    def _make_handoff(
        self,
        *,
        modality: str,
        anchor: Dict[str, Any],
        clinical_text: str,
        timestamp: str,
        offline_queued: bool,
    ) -> Tier1Handoff:
        return {
            "patient_id": anchor.get("active_patient_id"),
            "source_modality": modality,
            "anchor_method": anchor.get("anchor_method"),
            "raw_clinical_text": clinical_text,
            "timestamp": timestamp,
            "offline_queued": offline_queued,
        }

    def _result(
        self,
        *,
        modality: str,
        raw_transcript: str,
        clinical_text: str,
        anchor: Dict[str, Any],
        timestamp: str,
        corrections: Optional[List[Dict[str, str]]] = None,
        speech_timestamps: Optional[List[Dict[str, int]]] = None,
        offline_queued: bool = False,
        edge_flushed_count: int = 0,
        edge_queue_id: Optional[str] = None,
    ) -> Tier1IngestionResult:
        has_content = _has_clinical_signal(clinical_text)
        anchored = anchor.get("status") == "ANCHORED"
        if anchored and offline_queued:
            status = "OFFLINE_QUEUED"
            message = "Capture is AES-256-GCM encrypted and queued until connectivity returns."
        elif anchored and has_content:
            status = "READY"
            message = "Patient context anchored; clinical text is ready for Tier 2."
        elif anchored:
            status = "IGNORED_OR_UNANCHORED"
            message = "No clinical information was detected. Please provide a clinical observation."
        else:
            status = "IGNORED_OR_UNANCHORED"
            message = anchor.get("message", UNANCHORED_MESSAGE)

        handoff = self._make_handoff(
            modality=modality,
            anchor=anchor,
            clinical_text=clinical_text,
            timestamp=timestamp,
            offline_queued=offline_queued,
        )
        return {
            "status": status,
            "message": message,
            "handoff": handoff,
            "patient_context_anchor": anchor,
            "raw_transcript": raw_transcript,
            "verbal_corrections": corrections or [],
            "speech_timestamps": speech_timestamps or [],
            "edge_flushed_count": edge_flushed_count,
            "edge_queue_id": edge_queue_id,
        }

    def ingest_text(
        self,
        text: str,
        *,
        selected_patient_id: Optional[str] = None,
        image_input: Optional[Union[str, bytes]] = None,
        staff_name: str = "Unknown Staff",
        is_online: Optional[bool] = None,
        current_time: Optional[float] = None,
    ) -> Tier1IngestionResult:
        if not isinstance(text, str):
            raise TypeError("Typed clinical text must be a string.")
        if is_online is False and self.edge_buffer is None:
            raise RuntimeError("Offline capture requires an OfflineEdgeBuffer.")
        now, timestamp = self._timestamp(current_time)
        clinical_signal = _has_clinical_signal(text)
        anchor = self.anchor_session.process_input(
            selected_patient_id=selected_patient_id,
            image_input=image_input,
            audio_transcript=text,
            current_time=now,
            refresh_activity=clinical_signal,
        )
        clinical_text = anchor["cleaned_clinical_text"]
        edge_flushed_count = 0
        edge_queue_id = None
        offline_queued = False
        if self.edge_buffer is not None:
            online = self._network_is_online(is_online)
            if online:
                edge_flushed_count = self._flush_pending()
            elif anchor.get("status") == "ANCHORED" and clinical_signal:
                queue_anchor_method = self._queue_anchor_method(anchor)
                queued = self.edge_buffer.enqueue_payload(
                    text.encode("utf-8"),
                    patient_id=str(anchor["active_patient_id"]),
                    modality="TEXT",
                    anchor_method=queue_anchor_method,
                    metadata={"text_encoding": "utf-8", "staff_name": staff_name},
                    capture_timestamp_utc=timestamp,
                )
                edge_queue_id = queued["queue_id"]
                offline_queued = True
        return self._result(
            modality="TEXT",
            raw_transcript=text,
            clinical_text=clinical_text,
            anchor=anchor,
            timestamp=timestamp,
            offline_queued=offline_queued,
            edge_flushed_count=edge_flushed_count,
            edge_queue_id=edge_queue_id,
        )

    def ingest_audio(
        self,
        audio_path: Union[str, os.PathLike[str]],
        *,
        selected_patient_id: Optional[str] = None,
        image_input: Optional[Union[str, bytes]] = None,
        staff_name: str = "Unknown Staff",
        is_online: Optional[bool] = None,
        current_time: Optional[float] = None,
    ) -> Tier1IngestionResult:
        if is_online is False and self.edge_buffer is None:
            raise RuntimeError("Offline capture requires an OfflineEdgeBuffer.")
        now, timestamp = self._timestamp(current_time)
        if not str(audio_path):
            anchor = self.anchor_session.process_input(
                selected_patient_id=selected_patient_id,
                image_input=image_input,
                audio_transcript="",
                current_time=now,
            )
            return self._result(
                modality="AUDIO",
                raw_transcript="",
                clinical_text="",
                anchor=anchor,
                timestamp=timestamp,
            )
        audio, sample_rate = self.audio_loader(audio_path)
        audio = _resample_audio(audio, sample_rate)
        segmented_audio, speech_timestamps = self.vad_segmenter(audio)
        if np.asarray(segmented_audio).size == 0:
            anchor = self.anchor_session.process_input(
                selected_patient_id=selected_patient_id,
                image_input=image_input,
                current_time=now,
                refresh_activity=False,
            )
            return self._result(
                modality="AUDIO",
                raw_transcript="",
                clinical_text="",
                anchor=anchor,
                timestamp=timestamp,
                speech_timestamps=speech_timestamps,
            )
        segmented_audio = _normalize_audio(segmented_audio)

        capture_anchor = self.anchor_session.process_input(
            selected_patient_id=selected_patient_id,
            image_input=image_input,
            current_time=now,
            refresh_activity=False,
        )
        edge_flushed_count = 0
        if self.edge_buffer is not None:
            online = self._network_is_online(is_online)
            if not online:
                if capture_anchor.get("status") != "ANCHORED":
                    return self._result(
                        modality="AUDIO",
                        raw_transcript="",
                        clinical_text="",
                        anchor=capture_anchor,
                        timestamp=timestamp,
                        speech_timestamps=speech_timestamps,
                    )
                queue_anchor_method = self._queue_anchor_method(capture_anchor)
                queued = self.edge_buffer.enqueue_payload(
                    _encode_segmented_wav(segmented_audio),
                    patient_id=str(capture_anchor["active_patient_id"]),
                    modality="AUDIO",
                    anchor_method=queue_anchor_method,
                    metadata={
                        "payload_format": "wav-pcm-s16le",
                        "sample_rate_hz": _AUDIO_SAMPLE_RATE,
                        "speech_timestamps": speech_timestamps,
                        "staff_name": staff_name,
                    },
                    capture_timestamp_utc=timestamp,
                )
                return self._result(
                    modality="AUDIO",
                    raw_transcript="",
                    clinical_text="",
                    anchor=capture_anchor,
                    timestamp=timestamp,
                    speech_timestamps=speech_timestamps,
                    offline_queued=True,
                    edge_queue_id=queued["queue_id"],
                )
            edge_flushed_count = self._flush_pending()

        raw_transcript = self.transcriber(segmented_audio)
        clinical_signal = _has_clinical_signal(raw_transcript)
        anchor = self.anchor_session.process_input(
            selected_patient_id=selected_patient_id,
            image_input=image_input,
            audio_transcript=raw_transcript,
            current_time=now,
            refresh_activity=clinical_signal,
        )
        clinical_text = anchor["cleaned_clinical_text"]
        return self._result(
            modality="AUDIO",
            raw_transcript=raw_transcript,
            clinical_text=clinical_text,
            anchor=anchor,
            timestamp=timestamp,
            speech_timestamps=speech_timestamps,
            edge_flushed_count=edge_flushed_count,
        )

    async def ingest_visual_chart_stub(
        self,
        image_batch: Union[VisualInput, Sequence[VisualInput]],
        *,
        selected_patient_id: Optional[str] = None,
        mock_vlm_response: Optional[Any] = None,
        is_online: Optional[bool] = None,
        completion_callback: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Capture a chart, encrypt it offline, or queue asynchronous VLM work."""
        return self.submit_visual_chart_async(
            image_batch,
            selected_patient_id=selected_patient_id,
            mock_vlm_response=mock_vlm_response,
            is_online=is_online,
            completion_callback=completion_callback,
        )

    def submit_visual_chart_async(
        self,
        visual_input: Union[str, bytes, os.PathLike[str], Sequence[Union[str, bytes, os.PathLike[str]]]],
        *,
        selected_patient_id: Optional[str] = None,
        mock_vlm_response: Optional[Any] = None,
        is_online: Optional[bool] = None,
        completion_callback: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Capture visual bytes offline or return an asynchronous online job."""
        if is_online is False and self.edge_buffer is None:
            raise RuntimeError("Offline capture requires an OfflineEdgeBuffer.")
        from tier1_perception.visual_chart_pipeline import submit_visual_chart_async

        inputs = (
            [visual_input]
            if isinstance(visual_input, (str, bytes, os.PathLike))
            else list(visual_input)
        )
        if not inputs:
            raise ValueError("At least one image or PDF chart is required.")

        if self.edge_buffer is not None and not self._network_is_online(is_online):
            return self._queue_visual_inputs(
                inputs,
                selected_patient_id=selected_patient_id,
            )
        edge_flushed_count = self._flush_pending() if self.edge_buffer is not None else 0
        job_id = submit_visual_chart_async(
            visual_input,
            anchor_session=self.anchor_session,
            selected_patient_id=selected_patient_id,
            mock_vlm_response=mock_vlm_response,
            completion_callback=completion_callback,
        )
        return {
            "status": "PROCESSING",
            "job_id": job_id,
            "queued_count": len(inputs),
            "edge_flushed_count": edge_flushed_count,
            "inference_enabled": True,
        }

    def _queue_visual_inputs(
        self,
        inputs: Sequence[VisualInput],
        *,
        selected_patient_id: Optional[str],
    ) -> Dict[str, Any]:
        from tier1_perception.visual_chart_pipeline import (
            _read_visual_source,
            _scan_image_for_mrn,
        )

        now, timestamp = self._timestamp(None)
        sources = [_read_visual_source(source) for source in inputs]
        scanned_mrns = {
            mrn
            for raw, _ in sources
            if (mrn := _scan_image_for_mrn(raw)) is not None
        }
        anchor = self.anchor_session.process_input(
            selected_patient_id=selected_patient_id,
            current_time=now,
            refresh_activity=False,
        )
        active_patient_id = anchor.get("active_patient_id")
        if len(scanned_mrns) > 1:
            return {
                "status": "CONTEXT_MISMATCH_ALERT",
                "message": "The captured chart pages contain conflicting patient QR identifiers.",
                "patient_id": active_patient_id,
                "detected_patient_ids": sorted(scanned_mrns),
            }
        scanned_mrn = next(iter(scanned_mrns), None)
        if active_patient_id and scanned_mrn and active_patient_id != scanned_mrn:
            return {
                "status": "CONTEXT_MISMATCH_ALERT",
                "message": "The chart QR identifier does not match the active patient.",
                "patient_id": active_patient_id,
                "detected_patient_id": scanned_mrn,
            }
        if not active_patient_id and scanned_mrn:
            anchor = self.anchor_session.process_input(
                image_input=scanned_mrn,
                current_time=now,
                refresh_activity=False,
            )
            active_patient_id = anchor.get("active_patient_id")
        if anchor.get("status") != "ANCHORED" or not active_patient_id:
            return {
                "status": "UNANCHORED",
                "message": (
                    "Select a roster patient or scan a roster-matched wristband before "
                    "offline chart capture."
                ),
            }

        queue_anchor_method = self._queue_anchor_method(
            anchor,
            visual_chart=True,
        )
        if scanned_mrn:
            queue_anchor_method = "CAMERA_QR_SCAN"
        group_id = str(uuid.uuid4())
        queue_ids = []
        for index, (raw, suffix) in enumerate(sources):
            capture_timestamp = (
                datetime.fromisoformat(timestamp) + timedelta(microseconds=index)
            ).isoformat()
            queued = self.edge_buffer.enqueue_payload(
                raw,
                patient_id=str(active_patient_id),
                modality="VISUAL_CHART",
                anchor_method=queue_anchor_method,
                metadata={
                    "file_suffix": suffix,
                    "capture_group_id": group_id,
                    "capture_index": index,
                    "capture_count": len(sources),
                },
                capture_timestamp_utc=capture_timestamp,
            )
            queue_ids.append(queued["queue_id"])
        return {
            "status": "QUEUED_OFFLINE",
            "message": "Raw chart bytes were AES-256-GCM encrypted at capture time.",
            "queue_ids": queue_ids,
            "patient_id": active_patient_id,
            "anchor_method": queue_anchor_method,
        }

    def get_visual_chart_job(self, job_id: str) -> Dict[str, Any]:
        from tier1_perception.visual_chart_pipeline import get_visual_chart_job

        return get_visual_chart_job(job_id)

    def resume_pending_visual_job(
        self,
        job_id: str,
        selected_patient_id: str,
        *,
        completion_callback: Optional[
            Callable[[Dict[str, Any]], Dict[str, Any]]
        ] = None,
    ) -> str:
        from tier1_perception.visual_chart_pipeline import resume_pending_visual_job

        return resume_pending_visual_job(
            job_id,
            selected_patient_id,
            anchor_session=self.anchor_session,
            completion_callback=completion_callback,
        )


async def ingest_visual_chart_stub(
    image_batch: Union[VisualInput, Sequence[VisualInput]],
    *,
    anchor_session: Optional[PatientContextAnchor] = None,
    selected_patient_id: Optional[str] = None,
    mock_vlm_response: Optional[Any] = None,
    edge_buffer: Optional[OfflineEdgeBuffer] = None,
    edge_pipeline_callback: Optional[EdgePipelineCallback] = None,
    is_online: Optional[bool] = None,
    completion_callback: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compatibility entry point for online and offline visual chart capture."""
    controller = Tier1IngestionController(
        anchor_session=anchor_session,
        edge_buffer=edge_buffer,
        edge_pipeline_callback=edge_pipeline_callback,
    )
    return controller.submit_visual_chart_async(
        image_batch,
        selected_patient_id=selected_patient_id,
        mock_vlm_response=mock_vlm_response,
        is_online=is_online,
        completion_callback=completion_callback,
    )


if __name__ == "__main__":
    import asyncio
    import time
    from tempfile import TemporaryDirectory

    def mock_vad(samples: AudioArray) -> tuple[AudioArray, List[Dict[str, int]]]:
        return samples, [{"start": 0, "end": int(samples.size)}]

    def mock_transcriber(_: AudioArray) -> str:
        return "Bed 1 Jonathan Harker, blood pressure 120/80."

    with TemporaryDirectory() as temporary_directory:
        audio_path = Path(temporary_directory) / "spoken-anchor.wav"
        audio_path.write_bytes(_encode_segmented_wav(np.zeros(_AUDIO_SAMPLE_RATE, dtype=np.float32)))

        controller = Tier1IngestionController(
            vad_segmenter=mock_vad,
            transcriber=mock_transcriber,
        )
        audio_result = controller.ingest_audio(str(audio_path), current_time=100)
        assert audio_result["handoff"]["patient_id"] == "MRN48291"
        print("Test 1 Path A:", audio_result["status"], audio_result["handoff"])

        text_result = controller.ingest_text(
            "Assessment:\nBlood pressure 120/80.\nPlan: monitor response.",
            current_time=110,
        )
        assert text_result["handoff"]["anchor_method"] == "ACTIVE_SESSION"
        assert "\n" in text_result["handoff"]["raw_clinical_text"]
        print("Test 2 Path B:", text_result["status"], text_result["handoff"])

        vague_result = controller.ingest_text("Hi.", current_time=120)
        assert vague_result["status"] == "IGNORED_OR_UNANCHORED"
        print("Test 3 Vague input:", vague_result["status"])

        expiry_controller = Tier1IngestionController(
            anchor_session=PatientContextAnchor(),
        )
        expiry_controller.ingest_text(
            "Assessment: stable.",
            selected_patient_id="Bed 1",
            current_time=300,
        )
        expired_result = expiry_controller.ingest_text("Blood pressure 120/80.", current_time=481)
        assert expired_result["patient_context_anchor"]["session_expired"]
        assert expired_result["handoff"]["patient_id"] is None
        print("Test 4 Expiry:", expired_result["status"])

        from PIL import Image, ImageDraw
        from tier1_perception.visual_chart_pipeline import mock_vlm_response

        visual_path = Path(temporary_directory) / "monitor.png"
        visual_image = Image.new("RGB", (800, 500), "black")
        draw = ImageDraw.Draw(visual_image)
        draw.text((40, 40), "HR: 135 bpm  BP: 165/95  SpO2: 89%  MRN48291", fill="white")
        visual_image.save(visual_path)
        visual_job = asyncio.run(
            controller.ingest_visual_chart_stub(
                [str(visual_path)],
                mock_vlm_response=mock_vlm_response,
            )
        )
        visual_result = (
            controller.get_visual_chart_job(visual_job["job_id"])
            if visual_job["status"] == "PROCESSING"
            else visual_job
        )
        while visual_result.get("status") == "PROCESSING":
            time.sleep(0.01)
            visual_result = controller.get_visual_chart_job(visual_job["job_id"])
        assert visual_result["tier1_handoff"]["source_modality"] == "VISUAL_CHART"
        print("Visual chart worker:", visual_result["status"])
