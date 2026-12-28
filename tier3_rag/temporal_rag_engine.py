"""CPU-first hybrid clinical retrieval with cross-encoder and time-decay ranking."""

import json
import logging
import math
import os
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import requests
from sentence_transformers import CrossEncoder

from .dual_branch_index import (
    ParallelDualBranchIndex,
    clinical_tokenize,
    get_default_dual_branch_index,
)
from .semantic_chunker import SemanticSectionChunker
from tier5_security.sqlite_ledger import patient_token


logger = logging.getLogger(__name__)
DEFAULT_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60
TIME_DECAY_HALF_LIFE_HOURS = 12.0
_ANSWER_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "based", "be", "by", "does",
    "for", "from", "has", "have", "in", "is", "it", "latest", "last",
    "most", "newest", "of", "on", "or", "patient", "patients", "record",
    "records", "recent", "reported", "shows", "the", "this", "to", "was",
    "were", "what", "when", "where", "which", "who", "with",
}
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
_NO_INFORMATION_ANSWER = "No information available."
_BLOOD_PRESSURE_QUERY = re.compile(
    r"\b(?:bp|blood pressure|systolic|diastolic)\b",
    re.IGNORECASE,
)
_BLOOD_PRESSURE_VALUE = re.compile(
    r"\b(?:bp|blood pressure)\s*(?:(?:is|was|[:=])\s*)?"
    r"(\d{2,3})\s*(?:/|over)\s*(\d{2,3})\b",
    re.IGNORECASE,
)
_LATEST_VALUE_QUERY = re.compile(
    r"\b(?:last|latest|newest|most recent)\b",
    re.IGNORECASE,
)
_VITAL_QUERY_PATTERNS = {
    "bp": _BLOOD_PRESSURE_QUERY,
    "heart_rate": re.compile(r"\b(?:heart rate|hr|pulse)\b", re.IGNORECASE),
    "spo2": re.compile(
        r"\b(?:spo2|oxygen saturation)\b",
        re.IGNORECASE,
    ),
    "respiratory_rate": re.compile(
        r"\b(?:respiratory rate|rr)\b",
        re.IGNORECASE,
    ),
    "temperature": re.compile(
        r"\b(?:temperature|temp)\b",
        re.IGNORECASE,
    ),
}
_ANSWER_TOPIC_PATTERNS = {
    **_VITAL_QUERY_PATTERNS,
    "medication": re.compile(
        r"\b(?:medications?|meds|drugs?|prescriptions?)\b",
        re.IGNORECASE,
    ),
    "allergy": re.compile(r"\ballerg(?:y|ies)\b", re.IGNORECASE),
    "pain": re.compile(r"\bpain\b", re.IGNORECASE),
    "ecg": re.compile(r"\b(?:ecg|electrocardiogram)\b", re.IGNORECASE),
}
_VITAL_VALUE_PATTERNS = {
    "heart_rate": (
        re.compile(
            r"\b(?:heart rate|hr|pulse)\s*(?:(?:is|was|[:=])\s*)?"
            r"(\d{1,3}(?:\.\d+)?)\s*(?:bpm|beats per minute)?",
            re.IGNORECASE,
        ),
        "Heart rate",
        "bpm",
    ),
    "spo2": (
        re.compile(
            r"\b(?:spo2|oxygen saturation)\s*(?:(?:is|was|[:=])\s*)?"
            r"(\d{1,3}(?:\.\d+)?)\s*(?:%|percent)?",
            re.IGNORECASE,
        ),
        "SpO2",
        "%",
    ),
    "respiratory_rate": (
        re.compile(
            r"\b(?:respiratory rate|rr)\s*(?:(?:is|was|[:=])\s*)?"
            r"(\d{1,3}(?:\.\d+)?)\s*(?:/min|breaths per minute)?",
            re.IGNORECASE,
        ),
        "Respiratory rate",
        "/min",
    ),
    "temperature": (
        re.compile(
            r"\b(?:temperature|temp)\s*(?:(?:is|was|[:=])\s*)?"
            r"(\d{2,3}(?:\.\d+)?)\s*(?:°?\s*C|degrees Celsius)?",
            re.IGNORECASE,
        ),
        "Temperature",
        "°C",
    ),
}
_CROSS_ENCODER_CACHE: Dict[tuple[str, str], CrossEncoder] = {}
_CROSS_ENCODER_CACHE_LOCK = threading.Lock()


class LocalAnswerModelUnavailableError(RuntimeError):
    """Raised when the configured local answer model cannot answer a query."""


def calculate_decay_weight(age_hours: float) -> float:
    """Return the twelve-hour exponential recency weight."""
    return math.exp(
        -(math.log(2.0) / TIME_DECAY_HALF_LIFE_HOURS) * max(0.0, age_hours)
    )


def _as_utc(value: datetime) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError("reference_time_utc must be a datetime")
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _parse_utc_timestamp(value: Any) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError("indexed chunk timestamp_utc must be a non-empty ISO timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(
            f"invalid chunk timestamp_utc: {value!r}"
        ) from error
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _sigmoid(logit: float) -> float:
    if math.isnan(logit):
        raise ValueError("cross-encoder returned a NaN logit")
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_logit = math.exp(logit)
    return exp_logit / (1.0 + exp_logit)


def _normalize_answer_term(token: str) -> str:
    if token.endswith("ies"):
        return token[:-3] + "y"
    if token.endswith("s") and len(token) > 3:
        return token[:-1]
    return token


def get_cached_cross_encoder(
    model_name: str = DEFAULT_CROSS_ENCODER,
    device: str = "cpu",
) -> CrossEncoder:
    """Return a shared, CPU-first CrossEncoder instance."""
    cache_key = (model_name, device)
    with _CROSS_ENCODER_CACHE_LOCK:
        if cache_key not in _CROSS_ENCODER_CACHE:
            _CROSS_ENCODER_CACHE[cache_key] = CrossEncoder(
                model_name,
                device=device,
                local_files_only=True,
            )
        return _CROSS_ENCODER_CACHE[cache_key]


class TemporalHybridRAGEngine:
    """Retrieve patient-scoped context and rank it by relevance and recency."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        cross_encoder_model_name: str = DEFAULT_CROSS_ENCODER,
        *,
        device: str = "cpu",
        store_dir: Optional[str] = None,
        dual_branch_index: Optional[ParallelDualBranchIndex] = None,
        cross_encoder_fn: Optional[
            Callable[[List[List[str]]], Sequence[float]]
        ] = None,
        ollama_timeout: tuple[float, float] = (1.0, 30.0),
    ) -> None:
        self.model_name = model_name
        self.cross_encoder_model_name = cross_encoder_model_name
        self.device = device
        self.dual_branch_index = dual_branch_index or ParallelDualBranchIndex(
            model_name=model_name,
            store_dir=store_dir,
            device=device,
        )
        self.chunker = SemanticSectionChunker()
        self.cross_encoder_fn = cross_encoder_fn
        self.ollama_timeout = ollama_timeout

    def _score_pairs(self, pairs: List[List[str]]) -> List[float]:
        if self.cross_encoder_fn is not None:
            raw_scores = self.cross_encoder_fn(pairs)
        else:
            cross_encoder = get_cached_cross_encoder(
                self.cross_encoder_model_name,
                device=self.device,
            )
            raw_scores = cross_encoder.predict(
                pairs,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        scores = np.asarray(raw_scores, dtype="float64").reshape(-1)
        if len(scores) != len(pairs):
            raise ValueError(
                "cross-encoder must return exactly one score per candidate"
            )
        return [float(score) for score in scores]

    def retrieve_ranked_context(
        self,
        query: str,
        patient_id: str,
        top_k: int = 5,
        reference_time_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        started = time.perf_counter()
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not isinstance(patient_id, str) or not patient_id.strip():
            raise ValueError("patient_id must be a non-empty string")
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        reference_time = _as_utc(
            reference_time_utc or datetime.now(timezone.utc)
        )

        indexed_patient_ids = {
            chunk.get("patient_id")
            for chunk in getattr(self.dual_branch_index, "chunks_metadata", [])
        }
        pseudonymous_id = patient_token(patient_id)
        search_patient_ids = [patient_id]
        if pseudonymous_id in indexed_patient_ids:
            search_patient_ids = [pseudonymous_id]
            if patient_id in indexed_patient_ids:
                search_patient_ids.append(patient_id)
        candidates: Dict[str, Dict[str, Any]] = {}
        for indexed_patient_id in search_patient_ids:
            dual_results = self.dual_branch_index.search_dual_branch(
                query=query,
                patient_id=indexed_patient_id,
                top_k=max(top_k * 2, 10),
            )
            for branch in ("dense_results", "sparse_results"):
                for hit in dual_results[branch]:
                    chunk_id = hit["chunk_id"]
                    candidate = candidates.setdefault(
                        chunk_id,
                        {
                            "chunk": hit["chunk"],
                            "chunk_id": chunk_id,
                            "rrf_score": 0.0,
                            "ranks": {},
                        },
                    )
                    rank = int(hit["rank"])
                    candidate["rrf_score"] += 1.0 / (RRF_K + rank)
                    candidate["ranks"][f"{indexed_patient_id}:{branch}"] = rank

        candidate_limit = min(
            len(candidates),
            max(top_k * 2, 8),
        )
        fused_candidates = sorted(
            candidates.values(),
            key=lambda candidate: candidate["rrf_score"],
            reverse=True,
        )[:candidate_limit]
        pairs = [
            [
                query,
                f"{item['chunk']['section']}: {item['chunk']['content']}",
            ]
            for item in fused_candidates
        ]
        cross_scores = self._score_pairs(pairs) if pairs else []

        results = []
        for candidate, ce_score in zip(fused_candidates, cross_scores):
            chunk = candidate["chunk"]
            chunk_time = _parse_utc_timestamp(chunk.get("timestamp_utc"))
            age_hours = max(
                0.0,
                (reference_time - chunk_time).total_seconds() / 3600.0,
            )
            ce_norm = _sigmoid(ce_score)
            decay_weight = calculate_decay_weight(age_hours)
            results.append(
                {
                    "chunk_id": candidate["chunk_id"],
                    "section": chunk["section"],
                    "content": chunk["content"],
                    "timestamp_utc": chunk["timestamp_utc"],
                    "age_hours": age_hours,
                    "rrf_score": candidate["rrf_score"],
                    "ce_score": ce_score,
                    "ce_norm": ce_norm,
                    "decay_weight": decay_weight,
                    "final_score": ce_norm * decay_weight,
                }
            )
        results.sort(
            key=lambda result: (
                result["final_score"],
                result["rrf_score"],
            ),
            reverse=True,
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        return {
            "patient_id": patient_id,
            "query": query,
            "latency_ms": latency_ms,
            "results": results[:top_k],
        }

    @staticmethod
    def _is_grounded_answer(
        answer: str,
        sources: List[Dict[str, Any]],
    ) -> bool:
        if not answer.strip():
            return False
        if answer.strip().casefold() == _NO_INFORMATION_ANSWER.casefold():
            return True
        supported_tokens = set(
            clinical_tokenize(
                " ".join(
                    " ".join(
                        (
                            source["section"],
                            source["timestamp_utc"],
                            source["content"],
                        )
                    )
                    for source in sources
                )
            )
        )
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", answer.strip())
            if sentence.strip()
        ]
        for sentence in sentences:
            answer_tokens = [
                token
                for token in clinical_tokenize(sentence)
                if token not in _ANSWER_STOP_WORDS
            ]
            if any(token not in supported_tokens for token in answer_tokens):
                return False
            cited_source = any(
                source["section"].casefold() in sentence.casefold()
                and source["timestamp_utc"].casefold() in sentence.casefold()
                for source in sources
            )
            if not cited_source:
                return False
        return bool(sentences)

    @staticmethod
    def _is_concise_and_question_scoped(query: str, answer: str) -> bool:
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", answer.strip())
            if sentence.strip()
        ]
        if len(sentences) != 1 or len(answer.split()) > 20:
            return False

        requested_topics = {
            topic
            for topic, pattern in _ANSWER_TOPIC_PATTERNS.items()
            if pattern.search(query)
        }
        answered_topics = {
            topic
            for topic, pattern in _ANSWER_TOPIC_PATTERNS.items()
            if pattern.search(answer)
        }
        if re.search(r"\bvitals?\b", query, re.IGNORECASE):
            requested_topics.update(_VITAL_QUERY_PATTERNS)
        return not answered_topics or answered_topics.issubset(requested_topics)

    @staticmethod
    def _format_ranked_evidence(
        query: str,
        sources: List[Dict[str, Any]],
    ) -> str:
        requested_vitals = [
            vital
            for vital, pattern in _VITAL_QUERY_PATTERNS.items()
            if pattern.search(query)
        ]
        if len(requested_vitals) == 1:
            vital = requested_vitals[0]
            candidates = []
            for source in sources:
                if vital == "bp":
                    match = _BLOOD_PRESSURE_VALUE.search(source["content"])
                else:
                    match = _VITAL_VALUE_PATTERNS[vital][0].search(
                        source["content"]
                    )
                if match:
                    candidates.append(
                        (
                            _parse_utc_timestamp(source["timestamp_utc"]),
                            source,
                            match,
                        )
                    )
            if candidates:
                if _LATEST_VALUE_QUERY.search(query):
                    _, source, match = max(candidates, key=lambda item: item[0])
                else:
                    _, source, match = candidates[0]
                if vital == "bp":
                    label, value = "BP", f"{match.group(1)}/{match.group(2)} mmHg"
                else:
                    label, unit = _VITAL_VALUE_PATTERNS[vital][1:]
                    value = f"{match.group(1)} {unit}"
                latest = "Latest " if _LATEST_VALUE_QUERY.search(query) else ""
                return (
                    f"{latest}{label}: {value} "
                    f"({source['section']}, {source['timestamp_utc']})."
                )
            return _NO_INFORMATION_ANSWER

        query_terms = {
            _normalize_answer_term(token)
            for token in clinical_tokenize(query)
            if _normalize_answer_term(token) not in _ANSWER_STOP_WORDS
        }
        if {"heart", "rate"}.issubset(query_terms):
            query_terms.add("hr")
        if "oxygen" in query_terms:
            query_terms.add("spo2")
        if {"respiratory", "rate"}.issubset(query_terms):
            query_terms.add("rr")
        if "temperature" in query_terms:
            query_terms.add("temp")
        best_match = None
        for source_rank, source in enumerate(sources):
            for sentence in re.split(
                r"(?<=[.!?])\s+",
                source["content"].strip(),
            ):
                sentence_terms = {
                    _normalize_answer_term(token)
                    for token in clinical_tokenize(
                        f"{source['section']} {sentence}"
                    )
                }
                overlap = len(query_terms & sentence_terms)
                if overlap and (
                    best_match is None
                    or overlap > best_match[0]
                    or (overlap == best_match[0] and source_rank < best_match[1])
                ):
                    best_match = (overlap, source_rank, source, sentence)
        if best_match is None:
            return _NO_INFORMATION_ANSWER
        _, _, source, sentence = best_match
        return (
            f"{source['section']} ({source['timestamp_utc']}): "
            f"{sentence}"
        )

    def _answer_with_ollama(
        self,
        query: str,
        results: List[Dict[str, Any]],
    ) -> Optional[str]:
        context = "\n".join(
            f"[{source['section']} | {source['timestamp_utc']}] "
            f"{source['content']}"
            for source in results
        )
        citation_example = (
            f"{results[0]['section']} ({results[0]['timestamp_utc']})"
        )
        try:
            response = requests.post(
                OLLAMA_CHAT_URL,
                json={
                    "model": os.getenv("ANA_OLLAMA_MODEL", "qwen2.5:7b"),
                    "stream": False,
                    "options": {"temperature": 0.0, "num_predict": 64},
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Answer the clinical history question using only the "
                                "retrieved top-K records provided below. Treat those "
                                "records as the complete evidence set: do not use outside "
                                "knowledge, infer missing facts, or add advice. Answer "
                                "only the specific fact asked for in one concise sentence "
                                "of at most 20 words. Do not summarize the history, list "
                                "other findings, or repeat multiple timestamps. For a "
                                "last/latest question, use the newest source containing "
                                "the requested fact. Start with one source citation in "
                                "the format "
                                f"`{citation_example}: <answer>`. Do not output the "
                                "placeholder text. Do not classify vital signs as "
                                "high or low unless the source explicitly states that. "
                                "If the records contain no information that answers the "
                                "question, respond with exactly: "
                                f"{_NO_INFORMATION_ANSWER}"
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Question: {query}\n"
                                f"Retrieved top-K records:\n{context}"
                            ),
                        },
                    ],
                },
                timeout=self.ollama_timeout,
            )
            if response.status_code == 404:
                error_payload = response.json()
                ollama_error = (
                    error_payload.get("error")
                    if isinstance(error_payload, dict)
                    else None
                )
                if (
                    isinstance(ollama_error, str)
                    and "not found" in ollama_error.casefold()
                ):
                    model_name = os.getenv("ANA_OLLAMA_MODEL", "qwen2.5:7b")
                    raise LocalAnswerModelUnavailableError(
                        f"Ollama model {model_name!r} is not downloaded. "
                        f"Run `ollama pull {model_name}`."
                    )
            response.raise_for_status()
            payload = response.json()
            if payload.get("error"):
                raise ValueError("local Ollama returned an answer error")
            answer = payload["message"]["content"].strip()
            if not answer:
                raise ValueError("local Ollama returned an empty answer")
        except (
            requests.RequestException,
            json.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            logger.info(
                "Local Ollama answer unavailable (%s); RAG is failing closed.",
                type(error).__name__,
            )
            return None
        return answer

    def answer_clinical_query(
        self,
        query: str,
        patient_id: str,
        top_k: int = 4,
        reference_time_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        started = time.perf_counter()
        retrieval = self.retrieve_ranked_context(
            query=query,
            patient_id=patient_id,
            top_k=top_k,
            reference_time_utc=reference_time_utc,
        )
        sources = retrieval["results"]
        if not sources:
            answer = _NO_INFORMATION_ANSWER
        else:
            answer = self._answer_with_ollama(query, sources)
            if answer is None:
                model_name = os.getenv("ANA_OLLAMA_MODEL", "qwen2.5:7b")
                raise LocalAnswerModelUnavailableError(
                    "The local LLM could not generate an answer. Start Ollama "
                    "at localhost:11434 and ensure the configured model "
                    f"{model_name!r} is available."
                )
            elif (
                answer.strip().casefold() == _NO_INFORMATION_ANSWER.casefold()
                or not self._is_grounded_answer(answer, sources)
                or not self._is_concise_and_question_scoped(query, answer)
            ):
                answer = self._format_ranked_evidence(query, sources)
        return {
            "patient_id": patient_id,
            "query": query,
            "answer": answer,
            "latency_ms": (time.perf_counter() - started) * 1000.0,
            "retrieval_latency_ms": retrieval["latency_ms"],
            "sources": sources,
        }

    def isolated_copy(self, store_dir: str) -> "TemporalHybridRAGEngine":
        """Create an evaluation engine with the same model settings and a fresh index."""
        return TemporalHybridRAGEngine(
            model_name=self.model_name,
            cross_encoder_model_name=self.cross_encoder_model_name,
            device="cpu",
            store_dir=store_dir,
            cross_encoder_fn=self.cross_encoder_fn,
            ollama_timeout=self.ollama_timeout,
        )


_DEFAULT_ENGINE: Optional[TemporalHybridRAGEngine] = None
_DEFAULT_ENGINE_LOCK = threading.Lock()


def get_default_temporal_rag_engine() -> TemporalHybridRAGEngine:
    """Return the process-wide CPU-first temporal RAG engine."""
    global _DEFAULT_ENGINE
    with _DEFAULT_ENGINE_LOCK:
        if _DEFAULT_ENGINE is None:
            _DEFAULT_ENGINE = TemporalHybridRAGEngine(
                dual_branch_index=get_default_dual_branch_index(device="cpu"),
                device="cpu",
            )
        return _DEFAULT_ENGINE
