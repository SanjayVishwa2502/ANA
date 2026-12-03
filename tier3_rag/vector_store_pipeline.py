"""Compatibility APIs backed by the persistent Tier 3 dense branch."""

from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np

from .dual_branch_index import ParallelDualBranchIndex


SEMANTIC_CHUNKS_DEFAULT: List[Dict[str, Any]] = [
    {
        "section": "CHIEF COMPLAINT",
        "content": "Retro-sternal chest pain and shortness of breath.",
        "hours_ago": 2.0,
    },
    {
        "section": "HISTORY OF PRESENT ILLNESS",
        "content": "Patient presented at 1400 hours with acute diaphoresis.",
        "hours_ago": 2.0,
    },
    {
        "section": "VITAL SIGNS",
        "content": "Sinus tachycardia at 135 bpm, BP 165/95, SpO2 89% on room air.",
        "hours_ago": 1.5,
    },
    {
        "section": "MEDICATIONS",
        "content": "Administered 0.4 mg sublingual nitroglycerin and 5000 unit Heparin bolus.",
        "hours_ago": 1.0,
    },
    {
        "section": "LABORATORY RESULTS",
        "content": "Stat ECG shows ST-segment elevation in leads V2 through V4.",
        "hours_ago": 0.5,
    },
]


def build_vector_store(
    chunks: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Any, Any, List[str], List[Dict[str, Any]]]:
    """Build a legacy batch view through the canonical dual-branch implementation."""
    selected_chunks = chunks or SEMANTIC_CHUNKS_DEFAULT
    with TemporaryDirectory(prefix="ana_rag_batch_") as store_dir:
        store = ParallelDualBranchIndex(store_dir=store_dir)
        store.add_chunks(selected_chunks)
        canonical_chunks = [
            store._canonical_chunk(chunk) for chunk in selected_chunks
        ]
        texts = [
            f"{chunk['section']}: {chunk['content']}"
            for chunk in canonical_chunks
        ]
        return store.faiss_index, store.embedder, texts, canonical_chunks


def search_vector_store(
    query: str,
    index: Any,
    embedder: Any,
    chunks: List[Dict[str, Any]],
    k: int = 2,
) -> List[Dict[str, Any]]:
    """Search a compatibility batch index using cosine similarity."""
    if k <= 0 or not chunks:
        return []
    is_cuda = str(getattr(embedder, "device", "")).startswith("cuda")
    if is_cuda:
        from tier1_perception.inference_gate import GPU_INFERENCE_LOCK

        with GPU_INFERENCE_LOCK:
            query_embeddings = embedder.encode([query], convert_to_numpy=True)
    else:
        query_embeddings = embedder.encode([query], convert_to_numpy=True)
    query_vector = np.asarray(query_embeddings, dtype="float32")
    if query_vector.ndim == 1:
        query_vector = query_vector.reshape(1, -1)
    faiss.normalize_L2(query_vector)
    scores, indices = index.search(query_vector, min(k, len(chunks)))
    retrieved = []
    for score, chunk_index in zip(scores[0], indices[0]):
        if 0 <= chunk_index < len(chunks):
            retrieved.append(
                {
                    "chunk": chunks[chunk_index],
                    "distance": float(1.0 - score),
                    "similarity_score": float(score),
                }
            )
    return retrieved
