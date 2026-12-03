"""
Tier 3: Historical Knowledge & Hybrid RAG Layer
Includes FAISS bi-encoder dense vector indexing, BM25 sparse lexical search,
Reciprocal Rank Fusion (RRF), Cross-Encoder re-ranking, and temporal decay scoring.
"""

from .dual_branch_index import (
    ParallelDualBranchIndex,
    clinical_tokenize,
    get_default_dual_branch_index,
)
from .hybrid_search_pipeline import run_hybrid_search
from .semantic_chunker import SemanticSectionChunker, load_mimic_records
from .temporal_rag_engine import TemporalHybridRAGEngine
from .rag_evaluator import (
    generate_synthetic_clinical_qa_dataset,
    run_ragas_evaluation,
)
from .vector_store_pipeline import (
    SEMANTIC_CHUNKS_DEFAULT,
    build_vector_store,
    search_vector_store,
)

__all__ = [
    "ParallelDualBranchIndex",
    "SemanticSectionChunker",
    "TemporalHybridRAGEngine",
    "clinical_tokenize",
    "get_default_dual_branch_index",
    "load_mimic_records",
    "generate_synthetic_clinical_qa_dataset",
    "run_ragas_evaluation",
    "build_vector_store",
    "search_vector_store",
    "run_hybrid_search",
    "SEMANTIC_CHUNKS_DEFAULT",
]
