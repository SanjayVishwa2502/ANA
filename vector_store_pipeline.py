"""Legacy entry point for the persistent Tier 3 dense vector branch."""

from tier3_rag.vector_store_pipeline import (
    SEMANTIC_CHUNKS_DEFAULT,
    build_vector_store,
    search_vector_store,
)


if __name__ == "__main__":
    index, embedder, _, chunks = build_vector_store()
    results = search_vector_store(
        "vital signs and ECG findings",
        index,
        embedder,
        chunks,
    )
    for result in results:
        print(
            f"[{result['chunk']['section']}] "
            f"cosine={result['similarity_score']:.4f}"
        )
