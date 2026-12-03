"""Shared lock for GPU-backed Whisper and local VLM inference."""

import threading

GPU_INFERENCE_LOCK = threading.Lock()
