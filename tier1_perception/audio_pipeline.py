"""
Tier 1: Audio Processing Pipeline (Silero-VAD + Whisper ASR + Verbal Error Recovery)
Ambient Nursing Ally (ANA) Project
"""

import base64
import binascii
import difflib
import os
import sys
import re
import time
import threading
import warnings
from typing import Dict, List, Optional, Tuple, Any, Union
from mrn_utils import extract_spoken_mrn, normalize_mrn

# Windows console cp1252 UTF-8 safety
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

warnings.filterwarnings("ignore")

WARD_ROSTER: Dict[str, Dict[str, str]] = {
    "Bed 1": {"patient_name": "Jonathan Harker", "mrn": "MRN48291"},
    "Bed 2": {"patient_name": "Mina Murray", "mrn": "MRN48292"},
}

UNANCHORED_MESSAGE = (
    "Please select a bed, scan a wristband QR, or state the Bed/MRN first."
)

_DIGIT_WORDS = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}
_DIGIT_TOKEN = r"(?:\d|zero|oh|one|two|three|four|five|six|seven|eight|nine)"
_VOICE_MRN_TRIGGER = re.compile(
    rf"^\s*(?P<prefix>(?:medical\s+record\s+number|m\s*r\s*n|mrn|"
    rf"patient\s+(?:(?:medical\s+record\s+number|mrn)\s*)?))"
    rf"(?P<value>\s*[:#-]?\s*(?:is\s*)?(?:\d{{4,}}|{_DIGIT_TOKEN}(?:[\s-]+{_DIGIT_TOKEN}){{3,}}))"
    rf"(?=$|[\s,.;:!?-])",
    re.IGNORECASE,
)
_VOICE_BED_TRIGGER = re.compile(r"^\s*(?P<bed>bed\s*[-#]?\s*\d+)\b", re.IGNORECASE)
_VOICE_INTRO = re.compile(
    r"^\s*(?:(?:charting|documenting|documentation)\s+for\s+|patient\s+)?"
    r"(?:(?:mr|mrs|ms|miss|dr)\.?\s+)?",
    re.IGNORECASE,
)
_VOICE_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")


class PatientContextAnchor:
    """Stateful, expiring patient-context gate for one nurse interaction session."""

    def __init__(
        self,
        timeout_seconds: int = 180,
        roster: Optional[Dict[str, Dict[str, str]]] = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.timeout_seconds = timeout_seconds
        self.roster = roster or WARD_ROSTER
        self.active_patient_id: Optional[str] = None
        self.last_activity_timestamp: Optional[float] = None
        self.anchor_method: Optional[str] = None
        self.session_expired = False
        self._lock = threading.RLock()

    def _resolve_roster_patient(self, value: Optional[str]) -> Optional[str]:
        if not value:
            return None

        candidate = re.sub(r"\s+", " ", value.strip()).casefold()
        normalized_mrn = normalize_mrn(value)
        if normalized_mrn:
            for entry in self.roster.values():
                if normalize_mrn(entry.get("mrn")) == normalized_mrn:
                    return normalized_mrn

        for bed, entry in self.roster.items():
            name = entry.get("patient_name", "")
            if candidate in {
                bed.casefold(),
                name.casefold(),
                name.split()[-1].casefold(),
            }:
                return normalize_mrn(entry.get("mrn"))

        best_match: Optional[str] = None
        best_score = 0.82
        for entry in self.roster.values():
            name = entry.get("patient_name", "")
            aliases = (name, name.split()[0], name.split()[-1])
            score = max(
                difflib.SequenceMatcher(None, candidate, alias.casefold()).ratio()
                for alias in aliases
            )
            if score > best_score:
                best_score = score
                best_match = normalize_mrn(entry.get("mrn"))
        return best_match

    @staticmethod
    def _decode_image_input(image_input: Optional[Union[str, bytes]]) -> Optional[str]:
        if image_input is None or image_input == "":
            return None

        if isinstance(image_input, str):
            direct_mrn = normalize_mrn(image_input)
            if direct_mrn:
                return direct_mrn
            embedded_mrn = extract_spoken_mrn(image_input)
            if embedded_mrn:
                return embedded_mrn

            if os.path.isfile(image_input):
                with open(image_input, "rb") as image_file:
                    image_bytes = image_file.read()
            elif image_input.startswith("data:image/") and "," in image_input:
                encoded_image = image_input.split(",", 1)[1]
                try:
                    image_bytes = base64.b64decode(encoded_image, validate=True)
                except (binascii.Error, ValueError):
                    return None
            else:
                return None
        elif isinstance(image_input, bytes):
            image_bytes = image_input
        else:
            raise TypeError("image_input must be an MRN string, image path, data URI, or bytes")

        try:
            import cv2
            import numpy as np
        except ImportError as error:
            raise RuntimeError(
                "QR image decoding requires opencv-contrib-python-headless; "
                "install the project requirements."
            ) from error

        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return None

        decoded_text, _, _ = cv2.QRCodeDetector().detectAndDecode(image)
        patient_id = normalize_mrn(decoded_text) or extract_spoken_mrn(decoded_text)
        if patient_id:
            return patient_id

        barcode_namespace = getattr(cv2, "barcode", None)
        barcode_detector_type = getattr(barcode_namespace, "BarcodeDetector", None)
        if barcode_detector_type is None:
            barcode_detector_type = getattr(cv2, "barcode_BarcodeDetector", None)
        if barcode_detector_type is not None:
            barcode_result = barcode_detector_type().detectAndDecode(image)
            for value in barcode_result:
                decoded_values = value if isinstance(value, (list, tuple)) else [value]
                for decoded_value in decoded_values:
                    if isinstance(decoded_value, str):
                        patient_id = normalize_mrn(decoded_value) or extract_spoken_mrn(decoded_value)
                        if patient_id:
                            return patient_id
        return None

    def _voice_anchor(self, transcript: str) -> Tuple[Optional[str], str]:
        mrn_match = _VOICE_MRN_TRIGGER.match(transcript)
        if mrn_match:
            spoken_value = mrn_match.group("value")
            digit_tokens = re.findall(
                r"\d|" + "|".join(_DIGIT_WORDS),
                spoken_value,
                re.IGNORECASE,
            )
            digits = "".join(
                _DIGIT_WORDS.get(token.lower(), token)
                for token in digit_tokens
            )
            normalized = normalize_mrn(digits)
            if normalized:
                clean_text = transcript[mrn_match.end():].lstrip(" \t,;:.-")
                return normalized, clean_text

        bed_match = _VOICE_BED_TRIGGER.match(transcript)
        if bed_match:
            bed_id = self._resolve_roster_patient(bed_match.group("bed"))
            if bed_id:
                remainder = transcript[bed_match.end():]
                words = list(_VOICE_WORD.finditer(remainder))
                for word_count in range(min(3, len(words)), 0, -1):
                    name_end = words[word_count - 1].end()
                    name_prefix = remainder[:name_end].strip(" \t,;:-")
                    if self._resolve_roster_patient(name_prefix) == bed_id:
                        remainder = remainder[name_end:]
                        break
                return bed_id, remainder.lstrip(" \t,;:.-")

        intro_match = _VOICE_INTRO.match(transcript)
        if intro_match:
            remainder = transcript[intro_match.end():]
            words = list(_VOICE_WORD.finditer(remainder))
            for word_count in range(min(3, len(words)), 0, -1):
                name_end = words[word_count - 1].end()
                name_prefix = remainder[:name_end].strip(" \t,;:-")
                patient_id = self._resolve_roster_patient(name_prefix)
                if patient_id:
                    return patient_id, remainder[name_end:].lstrip(" \t,;:.-")

        return None, transcript.strip()

    @staticmethod
    def _looks_like_anchor_attempt(transcript: str) -> bool:
        return bool(
            re.match(
                r"^\s*(?:bed\b|charting\s+for\b|document(?:ing|ation)\s+for\b|"
                r"patient\s+(?:mrn\s*)?\d|mrn\b|m\s*r\s*n\b|medical\s+record\s+number\b)",
                transcript,
                re.IGNORECASE,
            )
        )

    def process_input(
        self,
        selected_patient_id: Optional[str] = None,
        image_input: Optional[Union[str, bytes]] = None,
        audio_transcript: str = "",
        current_time: Optional[float] = None,
        refresh_activity: bool = True,
    ) -> Dict[str, Any]:
        """Anchor by roster, QR/image, or voice, and expire idle context."""
        now = time.time() if current_time is None else float(current_time)
        transcript = audio_transcript or ""

        with self._lock:
            expired_this_call = False
            if (
                self.active_patient_id is not None
                and self.last_activity_timestamp is not None
                and now - self.last_activity_timestamp > self.timeout_seconds
            ):
                self.active_patient_id = None
                self.last_activity_timestamp = None
                self.anchor_method = None
                self.session_expired = True
                expired_this_call = True

            candidates: List[Tuple[str, str, str]] = []
            invalid_input = False

            if selected_patient_id:
                roster_patient = self._resolve_roster_patient(selected_patient_id)
                if roster_patient:
                    candidates.append((roster_patient, "ROSTER_TAP", ""))
                else:
                    invalid_input = True

            image_patient = self._decode_image_input(image_input)
            if image_input not in (None, ""):
                if image_patient:
                    candidates.append((image_patient, "QR_SCAN", ""))
                else:
                    invalid_input = True

            voice_patient, cleaned_text = self._voice_anchor(transcript)
            if voice_patient:
                candidates.append((voice_patient, "VOICE_TRIGGER", cleaned_text))
            elif self._looks_like_anchor_attempt(transcript):
                invalid_input = True

            unique_patients = {candidate[0] for candidate in candidates}
            if len(unique_patients) > 1:
                self.active_patient_id = None
                self.last_activity_timestamp = None
                self.anchor_method = None
                return self._result(
                    status="UNANCHORED",
                    patient_id=None,
                    method=None,
                    cleaned_text=transcript.strip(),
                    now=now,
                    expired=expired_this_call,
                    message="Conflicting patient identifiers were supplied. Please verify the patient anchor.",
                )

            if invalid_input:
                self.active_patient_id = None
                self.last_activity_timestamp = None
                self.anchor_method = None
                return self._result(
                    status="UNANCHORED",
                    patient_id=None,
                    method=None,
                    cleaned_text=transcript.strip(),
                    now=now,
                    expired=expired_this_call,
                    message=UNANCHORED_MESSAGE,
                )

            if candidates:
                patient_id, method, voice_cleaned_text = candidates[0]
                self.active_patient_id = patient_id
                self.last_activity_timestamp = now
                self.anchor_method = method
                self.session_expired = False
                return self._result(
                    status="ANCHORED",
                    patient_id=patient_id,
                    method=method,
                    cleaned_text=voice_cleaned_text if method == "VOICE_TRIGGER" else cleaned_text,
                    now=now,
                    expired=expired_this_call,
                    message=f"Patient context anchored by {method}.",
                )

            if self.active_patient_id:
                if transcript.strip() and refresh_activity:
                    self.last_activity_timestamp = now
                return self._result(
                    status="ANCHORED",
                    patient_id=self.active_patient_id,
                    method="ACTIVE_SESSION",
                    cleaned_text=transcript.strip(),
                    now=now,
                    expired=expired_this_call,
                    message="Patient context continued from the active session.",
                )

            return self._result(
                status="UNANCHORED",
                patient_id=None,
                method=None,
                cleaned_text=transcript.strip(),
                now=now,
                expired=expired_this_call,
                message=UNANCHORED_MESSAGE,
            )

    def _result(
        self,
        status: str,
        patient_id: Optional[str],
        method: Optional[str],
        cleaned_text: str,
        now: float,
        expired: bool,
        message: str,
    ) -> Dict[str, Any]:
        expires_in = 0.0
        if self.active_patient_id and self.last_activity_timestamp is not None:
            expires_in = max(
                0.0,
                self.timeout_seconds - (now - self.last_activity_timestamp),
            )
        return {
            "status": status,
            "active_patient_id": patient_id,
            "anchor_method": method,
            "cleaned_clinical_text": cleaned_text,
            "expires_in_seconds": round(expires_in, 2),
            "last_activity_timestamp": self.last_activity_timestamp,
            "session_expired": expired or self.session_expired,
            "message": message,
            "anchored": status == "ANCHORED",
            "anchored_mrn": patient_id or "UNKNOWN",
            "source": method or "unanchored",
            "details": message,
        }


def run_vad(file_path: str, output_path: str = "segmented_audio.wav") -> Tuple[str, List[Dict[str, int]]]:
    """
    Apply the shared resilient loader and Silero segmenter to an audio file.
    Returns the path to the segmented audio and its source-sample timestamps.
    """
    if not os.path.exists(file_path):
        print(f"⚠️ Audio file not found at '{file_path}'. No speech segments produced.")
        return file_path, []

    from scipy.io import wavfile
    from tier1_perception.tier1_ingestion import (
        load_audio_resilient,
        segment_speech_silero,
    )

    audio, _ = load_audio_resilient(file_path)
    segmented_audio, speech_timestamps = segment_speech_silero(audio)
    if not speech_timestamps:
        print("   ⚠️ No speech boundaries detected; retaining the normalized audio.")
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    wavfile.write(
        output_path,
        16000,
        (segmented_audio * 32767).astype("int16"),
    )
    return output_path, speech_timestamps


def transcribe_audio(file_path: str, model_size: str = "base") -> str:
    """
    Transcribes segmented audio using OpenAI Whisper ASR.
    Returns only the transcript produced by Whisper; failures are not replaced
    with synthetic clinical content.
    """
    print(f"\n[Tier 1 Perception] 🔤 Transcribing '{file_path}' using Whisper '{model_size}'...")
    start_time = time.time()
    
    if not os.path.exists(file_path):
        print(f"   ⚠️ Audio file '{file_path}' unavailable. No transcript produced.")
        return ""

    try:
        import whisper
        model = whisper.load_model(model_size)
        result = model.transcribe(file_path, fp16=False)
        transcript = result.get("text", "").strip()
        elapsed = round(time.time() - start_time, 2)
        print(f"   ✅ ASR Transcription completed in {elapsed}s.")
        return transcript
    except Exception as e:
        print(f"   ⚠️ Whisper local inference failed ({e}). No transcript produced.")
        return ""


def verbal_error_recovery(transcript: str) -> Tuple[str, List[Dict[str, str]]]:
    """
    Verbal Error Recovery Node:
    Detects and rolls back mid-sentence nurse self-corrections
    (e.g., 'administer 10... wait, 0.4 milligrams' -> 'administer 0.4 milligrams').
    Matches clinical speech correction markers: 'wait,', 'scratch that,', 'correction:', 'I mean'.
    """
    corrections_logged: List[Dict[str, str]] = []
    
    correction_patterns = [
        # Pattern: "<incorrect> ... wait, <correct>"
        r"(\b[\w\.\d\s]+?)\s*\.{2,}\s*wait[,\s]+([\w\.\d]+(?:\s+milligrams|\s+mg|\s+units|\s+liters)?)",
        # Pattern: "<incorrect> scratch that <correct>"
        r"(\b[\w\.\d\s]+?)\s*scratch that[,\s]+([\w\.\d]+(?:\s+milligrams|\s+mg|\s+units|\s+liters)?)",
        # Pattern: "<incorrect> correction <correct>"
        r"(\b[\w\.\d\s]+?)\s*correction[,\s]+([\w\.\d]+(?:\s+milligrams|\s+mg|\s+units|\s+liters)?)"
    ]
    
    cleaned_transcript = transcript
    for pat in correction_patterns:
        matches = list(re.finditer(pat, cleaned_transcript, re.IGNORECASE))
        for m in matches:
            full_span = m.group(0)
            erroneous = m.group(1).strip()
            corrected = m.group(2).strip()
            corrections_logged.append({
                "original_slip": erroneous,
                "corrected_value": corrected,
                "pattern_matched": full_span
            })
            cleaned_transcript = cleaned_transcript.replace(full_span, corrected)
            
    if corrections_logged:
        print("\n[Tier 1 Perception] 🔄 Verbal Error Recovery Triggered:")
        for log in corrections_logged:
            print(f"   ⚠️ Self-Correction: Replaced '{log['original_slip']}' -> '{log['corrected_value']}'")
    else:
        print("\n[Tier 1 Perception] ✨ Verbal Error Recovery: No mid-sentence corrections detected.")
        
    return cleaned_transcript, corrections_logged


def verify_patient_context_anchoring(
    transcript: str,
    declared_mrn: Optional[str] = None,
    *,
    selected_patient_id: Optional[str] = None,
    image_input: Optional[Union[str, bytes]] = None,
    anchor_session: Optional[PatientContextAnchor] = None,
    current_time: Optional[float] = None,
) -> Dict[str, Any]:
    """Backward-compatible wrapper for the stateful three-way context gate."""
    session = anchor_session or PatientContextAnchor()
    qr_input = image_input if image_input is not None else declared_mrn
    return session.process_input(
        selected_patient_id=selected_patient_id,
        image_input=qr_input,
        audio_transcript=transcript,
        current_time=current_time,
    )


def run_perception_pipeline(
    audio_file_path: Optional[str] = None,
    declared_mrn: Optional[str] = None,
    *,
    selected_patient_id: Optional[str] = None,
    image_input: Optional[Union[str, bytes]] = None,
    anchor_session: Optional[PatientContextAnchor] = None,
) -> Dict[str, object]:
    """
    Executes Tier 1 end-to-end:
    VAD segmentation -> Whisper ASR -> Verbal Rollback / Error Recovery -> Patient Context Anchoring
    """
    print("\n=======================================================")
    print("🎙️ TIER 1: MULTIMODAL PERCEPTION & ACOUSTIC INGESTION")
    print("=======================================================")
    
    target_audio = audio_file_path or ""
    from tier1_perception.tier1_ingestion import Tier1IngestionController

    controller = Tier1IngestionController(anchor_session=anchor_session)
    if target_audio:
        result = controller.ingest_audio(
            target_audio,
            selected_patient_id=selected_patient_id,
            image_input=image_input if image_input is not None else declared_mrn,
        )
    else:
        anchor = (anchor_session or PatientContextAnchor()).process_input(
            selected_patient_id=selected_patient_id,
            image_input=image_input if image_input is not None else declared_mrn,
            audio_transcript="",
        )
        result = {
            "raw_transcript": "",
            "handoff": {
                "patient_id": anchor["active_patient_id"],
                "source_modality": "AUDIO",
                "anchor_method": anchor["anchor_method"],
                "raw_clinical_text": "",
                "timestamp": "",
                "offline_queued": False,
            },
            "patient_context_anchor": anchor,
            "speech_timestamps": [],
            "verbal_corrections": [],
        }

    return {
        "raw_transcript": result["raw_transcript"],
        "cleaned_transcript": result["handoff"]["raw_clinical_text"],
        "corrections_logged": result["verbal_corrections"],
        "audio_file": target_audio,
        "speech_timestamps": result["speech_timestamps"],
        "patient_context_anchor": result["patient_context_anchor"],
        "tier1_handoff": result["handoff"],
        "tier1_status": result.get("status", "IGNORED_OR_UNANCHORED"),
    }

if __name__ == "__main__":
    roster_session = PatientContextAnchor()
    print(roster_session.process_input(selected_patient_id="Bed 1", current_time=0))

    qr_session = PatientContextAnchor()
    print(qr_session.process_input(image_input="MRN48292", current_time=0))

    voice_session = PatientContextAnchor()
    print(voice_session.process_input(
        audio_transcript="Charting for Mr. Harker, patient reports chest pain.",
        current_time=0,
    ))

    expiry_session = PatientContextAnchor()
    expiry_session.process_input(selected_patient_id="Bed 1", current_time=0)
    print(expiry_session.process_input(audio_transcript="Hi.", current_time=181))
