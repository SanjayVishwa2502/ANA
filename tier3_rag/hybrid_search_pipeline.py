"""Compatibility API delegating hybrid retrieval to the temporal RAG engine."""

import math
from datetime import datetime, timezone
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional

from .dual_branch_index import (
    ParallelDualBranchIndex,
    get_default_dual_branch_index,
)
from .semantic_chunker import SemanticSectionChunker
from .temporal_rag_engine import (
    TemporalHybridRAGEngine,
    get_default_temporal_rag_engine,
)
from .vector_store_pipeline import SEMANTIC_CHUNKS_DEFAULT


def calculate_temporal_decay(
    hours_ago: float,
    half_life_hours: float = 12.0,
) -> float:
    """Return an exact exponential decay weight with the requested half-life."""
    return math.exp(
        -(math.log(2.0) / half_life_hours) * max(0.0, hours_ago)
    )


def _compatibility_engine(
    store: ParallelDualBranchIndex,
    use_cross_encoder: bool,
) -> TemporalHybridRAGEngine:
    if use_cross_encoder:
        return TemporalHybridRAGEngine(dual_branch_index=store)
    return TemporalHybridRAGEngine(
        dual_branch_index=store,
        cross_encoder_fn=lambda pairs: [0.0] * len(pairs),
    )


def run_hybrid_search(
    query: str,
    chunks: Optional[List[Dict[str, Any]]] = None,
    top_k: int = 3,
    use_cross_encoder: bool = True,
    apply_temporal_decay: bool = True,
    patient_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Preserve the legacy search shape while using temporal hybrid ranking."""
    if top_k <= 0:
        return {
            "query": query,
            "patient_id": patient_id,
            "results": [],
            "total_indexed": 0,
            "latency_ms": 0.0,
        }
    selected_chunks = SEMANTIC_CHUNKS_DEFAULT if chunks is None else chunks
    scoped_patient_id = patient_id or next(
        (
            chunk.get("patient_id")
            for chunk in selected_chunks
            if chunk.get("patient_id")
        ),
        "UNKNOWN",
    )
    use_shared_store = patient_id is not None or any(
        chunk.get("patient_id") for chunk in selected_chunks
    )

    if use_shared_store:
        engine = (
            get_default_temporal_rag_engine()
            if use_cross_encoder
            else _compatibility_engine(
                get_default_dual_branch_index(device="cpu"),
                use_cross_encoder=False,
            )
        )
        if chunks is not None:
            engine.dual_branch_index.add_chunks(chunks)
        return _run_with_engine(
            engine,
            query,
            scoped_patient_id,
            top_k,
            apply_temporal_decay,
        )

    with TemporaryDirectory(prefix="ana_rag_hybrid_") as store_dir:
        store = ParallelDualBranchIndex(store_dir=store_dir, device="cpu")
        engine = _compatibility_engine(store, use_cross_encoder)
        if selected_chunks:
            indexed_chunks = [
                {
                    **chunk,
                    "patient_id": chunk.get("patient_id", "UNKNOWN"),
                    "timestamp_utc": chunk.get("timestamp_utc")
                    or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                }
                for chunk in selected_chunks
            ]
            engine.dual_branch_index.add_chunks(indexed_chunks)
        return _run_with_engine(
            engine,
            query,
            scoped_patient_id,
            top_k,
            apply_temporal_decay,
        )


def _run_with_engine(
    engine: TemporalHybridRAGEngine,
    query: str,
    patient_id: str,
    top_k: int,
    apply_temporal_decay: bool,
) -> Dict[str, Any]:
    output = engine.retrieve_ranked_context(
        query=query,
        patient_id=patient_id,
        top_k=top_k,
    )
    results = []
    for rank, result in enumerate(output["results"], 1):
        final_score = result["final_score"]
        if not apply_temporal_decay:
            final_score = result["ce_norm"]
        results.append(
            {
                **result,
                "rank": rank,
                "score": final_score,
                "hours_ago": result["age_hours"],
                "cross_encoder_score": result["ce_score"],
                "final_score": final_score,
            }
        )
    if not apply_temporal_decay:
        results.sort(key=lambda result: result["final_score"], reverse=True)
    return {
        **output,
        "results": results,
        "total_indexed": len(engine.dual_branch_index.chunks_metadata),
    }


if __name__ == "__main__":
    output = run_hybrid_search(
        "vital signs and ECG findings",
        chunks=SemanticSectionChunker().chunk_clinical_document(
            "VITAL SIGNS: BP 165/95, HR 135, SpO2 89%.\n"
            "LABORATORY RESULTS: ST-segment elevation in leads V2-V4.",
            patient_id="MRN_DEMO",
        ),
        patient_id="MRN_DEMO",
        use_cross_encoder=False,
    )
    print(f"Query latency: {output['latency_ms']:.2f} ms")
    for result in output["results"]:
        print(
            f"[{result['section']}] score={result['final_score']:.4f} "
            f"content={result['content']}"
        )
