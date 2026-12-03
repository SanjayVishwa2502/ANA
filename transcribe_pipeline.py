"""Compatibility CLI for resilient audio loading, Silero-VAD, and Whisper."""

import argparse
import time

from tier1_perception.tier1_ingestion import (
    load_audio_resilient,
    segment_speech_silero,
    transcribe_audio_samples,
)


def transcribe_audio(file_path: str, model_size: str = "base") -> str:
    """Transcribe a caller-provided WAV/MP3 after shared audio normalization."""
    print(f"Loading Whisper '{model_size}' model...")
    audio, _ = load_audio_resilient(file_path)
    segmented_audio, _ = segment_speech_silero(audio)
    start_time = time.time()
    transcript = transcribe_audio_samples(segmented_audio, model_size)
    elapsed = round(time.time() - start_time, 2)

    print("\n--- Transcription Result ---")
    print(transcript)
    print(f"Time taken: {elapsed} seconds")
    return transcript


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transcribe a WAV or MP3 recording.")
    parser.add_argument("audio_path", help="Path to the audio recording.")
    parser.add_argument("--model-size", default="base")
    arguments = parser.parse_args()
    transcribe_audio(arguments.audio_path, arguments.model_size)
