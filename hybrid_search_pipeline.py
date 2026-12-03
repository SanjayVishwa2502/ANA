"""Legacy entry point for Tier 3 persistent hybrid search."""

from tier3_rag.hybrid_search_pipeline import (
    calculate_temporal_decay,
    run_hybrid_search as _run_hybrid_search,
)


def run_hybrid_search(
    query="vital signs and ECG findings",
    chunks=None,
    top_k=3,
    **kwargs
):
    """Preserve the legacy no-argument entry point and delegate to Tier 3."""
    return _run_hybrid_search(
        query=query,
        chunks=chunks,
        top_k=top_k,
        **kwargs
    )


if __name__ == "__main__":
    output = run_hybrid_search("vital signs and ECG findings")
    for result in output["results"]:
        print(
            f"[{result['section']}] score={result['rrf_score']:.4f} "
            f"content={result['content']}"
        )
