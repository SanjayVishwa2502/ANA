"""Compatibility CLI for the shared Tier 1 audio loader and Silero-VAD."""

import argparse
from typing import Dict, List, Optional, Tuple

import numpy as np

from tier1_perception.tier1_ingestion import (
    load_audio_resilient,
    segment_speech_silero,
)


def run_vad(
    file_path: str,
    output_path: Optional[str] = None,
) -> Tuple[np.ndarray, List[Dict[str, int]]]:
    """Load a user-provided WAV/MP3 and return normalized speech segments."""
    audio, _ = load_audio_resilient(file_path)
    segmented_audio, timestamps = segment_speech_silero(audio)
    if output_path:
        from scipy.io import wavfile

        wavfile.write(
            output_path,
            16000,
            (segmented_audio * 32767).astype(np.int16),
        )
    return segmented_audio, timestamps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ANA Silero-VAD on an audio file.")
    parser.add_argument("audio_path", help="Path to a WAV or MP3 recording.")
    parser.add_argument("--output", help="Optional path for the normalized segmented WAV.")
    arguments = parser.parse_args()
    _, segments = run_vad(arguments.audio_path, arguments.output)
    print(f"Detected {len(segments)} speech segment(s).")
