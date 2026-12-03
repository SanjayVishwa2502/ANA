"""Pluggable Whisper ASR with shared GPU gating and WER evaluation."""

import os
import re
import logging
from typing import Any, Dict, Optional, Union

from tier1_perception.inference_gate import GPU_INFERENCE_LOCK

logger = logging.getLogger(__name__)

_SUPPORTED_MODELS = {"base", "small", "medium", "large-v3"}


class DomainAdaptedASR:
    """Whisper baseline or merged PEFT adapter, guarded by the shared GPU lock."""

    def __init__(
        self,
        model_size: Optional[str] = None,
        lora_adapter_path: Optional[str] = None,
        device: Optional[str] = None,
        runtime_profile: str = "dev",
        backend: str = "whisper",
        compute_type: Optional[str] = None,
    ) -> None:
        if runtime_profile not in {"dev", "benchmark"}:
            raise ValueError("runtime_profile must be 'dev' or 'benchmark'")
        if backend not in {"whisper", "faster-whisper"}:
            raise ValueError("backend must be 'whisper' or 'faster-whisper'")
        if model_size is None:
            model_size = (
                "large-v3"
                if runtime_profile == "benchmark"
                else "small" if backend == "faster-whisper" else "base"
            )
        if model_size not in _SUPPORTED_MODELS:
            raise ValueError(
                "model_size must be one of: base, small, medium, large-v3"
            )
        import torch

        if lora_adapter_path and backend != "whisper":
            raise ValueError("LoRA adapters require the whisper backend.")
        self.model_size = model_size
        self.runtime_profile = runtime_profile
        self.backend = backend
        self.lora_adapter_path = lora_adapter_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.compute_type = compute_type or (
            "int8_float16" if self.device.startswith("cuda") else "int8"
        )
        self.model: Any = None
        self.processor: Any = None
        self.adapter_status = ""
        self._adapter_enabled = bool(
            lora_adapter_path and os.path.exists(lora_adapter_path)
        )
        self._load_model()

    def _load_model(self) -> None:
        import torch

        with GPU_INFERENCE_LOCK:
            if self.backend == "faster-whisper":
                try:
                    from faster_whisper import WhisperModel
                except ImportError as error:
                    raise ImportError(
                        "The faster-whisper backend requires faster-whisper to be installed."
                    ) from error
                self.model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                )
                self.adapter_status = "FASTER_WHISPER_READY"
                logger.info(
                    "runtime_profile=%s model=%s backend=%s compute_type=%s",
                    self.runtime_profile,
                    self.model_size,
                    self.backend,
                    self.compute_type,
                )
                return

            if self._adapter_enabled:
                try:
                    from peft import PeftModel
                    from transformers import (
                        WhisperForConditionalGeneration,
                        WhisperProcessor,
                    )
                except ImportError as error:
                    raise ImportError(
                        "Loading a LoRA adapter requires transformers and peft."
                    ) from error

                base_id = f"openai/whisper-{self.model_size}"
                self.processor = WhisperProcessor.from_pretrained(base_id)
                base_model = WhisperForConditionalGeneration.from_pretrained(
                    base_id,
                    torch_dtype=torch.float32,
                )
                self.model = PeftModel.from_pretrained(
                    base_model, self.lora_adapter_path
                ).merge_and_unload()
                self.model.eval()
                self.adapter_status = "LORA_ADAPTER_LOADED"
            else:
                import whisper

                self.model = whisper.load_model(self.model_size, device="cpu")
                self.adapter_status = "BASE_MODEL_READY_FOR_LORA"
        logger.info(
            "runtime_profile=%s model=%s backend=%s adapter_status=%s",
            self.runtime_profile,
            self.model_size,
            self.backend,
            self.adapter_status,
        )

    def transcribe(self, audio: Any, sampling_rate: int = 16000) -> str:
        """Transcribe a path or normalized audio samples using the selected model."""
        if self.backend == "faster-whisper":
            with GPU_INFERENCE_LOCK:
                segments, _ = self.model.transcribe(audio, beam_size=5)
                return " ".join(segment.text.strip() for segment in segments).strip()

        import torch

        with GPU_INFERENCE_LOCK:
            use_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
            if use_cuda:
                self.model.to(self.device)
            try:
                if self._adapter_enabled:
                    import numpy as np
                    import soundfile as sf
                    from scipy.signal import resample_poly

                    if isinstance(audio, (str, os.PathLike)):
                        samples, source_rate = sf.read(str(audio), dtype="float32")
                        if samples.ndim == 2:
                            samples = samples.mean(axis=1)
                        if source_rate != sampling_rate:
                            from math import gcd

                            divisor = gcd(int(source_rate), sampling_rate)
                            samples = resample_poly(
                                samples,
                                sampling_rate // divisor,
                                int(source_rate) // divisor,
                            )
                    else:
                        samples = np.asarray(audio, dtype=np.float32)
                    inputs = self.processor(
                        samples,
                        sampling_rate=sampling_rate,
                        return_tensors="pt",
                    )
                    input_features = inputs.input_features.to(self.device)
                    if use_cuda:
                        input_features = input_features.half()
                        self.model.half()
                    with torch.inference_mode():
                        generated = self.model.generate(input_features)
                    return self.processor.batch_decode(
                        generated, skip_special_tokens=True
                    )[0].strip()

                result = self.model.transcribe(
                    audio,
                    fp16=use_cuda,
                )
                return str(result.get("text", "")).strip()
            finally:
                if use_cuda:
                    self.model.to("cpu")
                    torch.cuda.empty_cache()


def evaluate_wer(reference_text: str, hypothesis_text: str) -> Dict[str, Any]:
    """Return punctuation-insensitive WER and its edit-operation counts."""
    import jiwer

    transform = jiwer.Compose(
        [
            jiwer.SubstituteRegexes({r"[^\w\s']": " "}),
            jiwer.ToLowerCase(),
            jiwer.RemovePunctuation(),
            jiwer.RemoveMultipleSpaces(),
            jiwer.Strip(),
            jiwer.ReduceToListOfListOfWords(),
        ]
    )
    normalized_reference = re.sub(r"\s+", " ", reference_text).strip()
    normalized_hypothesis = re.sub(r"\s+", " ", hypothesis_text).strip()
    result = jiwer.process_words(
        normalized_reference,
        normalized_hypothesis,
        reference_transform=transform,
        hypothesis_transform=transform,
    )
    reference_words = len(result.references[0]) if result.references else 0
    return {
        "wer_percent": round(result.wer * 100, 2),
        "substitutions": result.substitutions,
        "deletions": result.deletions,
        "insertions": result.insertions,
        "reference_words": reference_words,
    }
