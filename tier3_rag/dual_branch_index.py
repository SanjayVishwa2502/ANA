"""Persistent local FAISS + BM25 index over one canonical chunk corpus."""

import hashlib
import json
import logging
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from tier1_perception.inference_gate import GPU_INFERENCE_LOCK


logger = logging.getLogger(__name__)
_TOKEN_PATTERN = re.compile(r"<[a-z0-9_]+>|[a-z0-9]+(?:[./-][a-z0-9]+)*")
_EMBEDDER_CACHE: Dict[Tuple[str, str], SentenceTransformer] = {}
_EMBEDDER_CACHE_LOCK = threading.Lock()
_DEFAULT_INSTANCES: Dict[Tuple[str, str], "ParallelDualBranchIndex"] = {}
_DEFAULT_INSTANCES_LOCK = threading.Lock()


def clinical_tokenize(text: str) -> List[str]:
    """Keep clinical compounds intact while also indexing hyphenated components."""
    tokens = _TOKEN_PATTERN.findall(text.lower())
    components = [
        component
        for token in tokens
        if "-" in token
        for component in token.split("-")
        if component
    ]
    return tokens + components


class ParallelDualBranchIndex:
    """Keep ordered chunk metadata and dense FAISS vectors positionally aligned."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        store_dir: Optional[str] = None,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.store_dir = Path(store_dir) if store_dir else (
            Path(__file__).resolve().parents[1] / "rag_store"
        )
        self.metadata_path = self.store_dir / "chunks_metadata.json"
        self.faiss_path = self.store_dir / "faiss_dense.index"
        self.model_path = self.store_dir / "embedding_model.txt"
        self._lock = threading.RLock()
        self._embedder: Optional[SentenceTransformer] = None
        self._dimension: Optional[int] = None
        self.chunks_metadata: List[Dict[str, Any]] = []
        self._index = None
        self._load_store()

    @staticmethod
    def _canonical_chunk(chunk: Mapping[str, Any]) -> Dict[str, Any]:
        if not isinstance(chunk, Mapping):
            raise TypeError("each chunk must be a mapping")
        canonical = dict(chunk)
        section = canonical.get("section", "CLINICAL")
        content = canonical.get("content", "")
        patient_id = canonical.get("patient_id", "UNKNOWN")
        if not isinstance(section, str) or not isinstance(content, str):
            raise TypeError("chunk section and content must be strings")
        if not isinstance(patient_id, str) or not patient_id.strip():
            raise ValueError("chunk patient_id must be a non-empty string")
        canonical["section"] = section
        canonical["content"] = content
        canonical["patient_id"] = patient_id
        if not canonical.get("chunk_id"):
            identity = json.dumps(
                [
                    patient_id,
                    section,
                    content,
                    canonical.get("timestamp_utc"),
                    canonical.get("source_type"),
                ],
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
            )
            canonical["chunk_id"] = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        return canonical

    def _load_store(self) -> None:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        if self.metadata_path.exists():
            with self.metadata_path.open("r", encoding="utf-8") as file:
                loaded = json.load(file)
            if not isinstance(loaded, list):
                raise ValueError("chunks_metadata.json must contain a JSON list")
            self.chunks_metadata = [self._canonical_chunk(item) for item in loaded]

        stored_model_name = (
            self.model_path.read_text(encoding="utf-8").strip()
            if self.model_path.exists()
            else None
        )
        model_changed = (
            stored_model_name is not None
            and stored_model_name != self.model_name
        )
        if self.faiss_path.exists() and not model_changed:
            self._index = faiss.read_index(str(self.faiss_path))
            self._dimension = self._index.d
        if self._index is not None and not self.chunks_metadata:
            raise ValueError("FAISS index exists without canonical chunk metadata")
        needs_rebuild = (
            model_changed
            or self._index is None
            or self._index.ntotal != len(self.chunks_metadata)
            or self._index.metric_type != faiss.METRIC_INNER_PRODUCT
        )
        if needs_rebuild:
            self._rebuild_index()
            if self.chunks_metadata:
                self._persist()

    @property
    def faiss_index(self):
        return self._index

    @property
    def embedder(self) -> SentenceTransformer:
        return self._get_embedder()

    def _get_embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            cache_key = (self.model_name, self.device)
            with _EMBEDDER_CACHE_LOCK:
                self._embedder = _EMBEDDER_CACHE.get(cache_key)
                if self._embedder is None:
                    try:
                        self._embedder = SentenceTransformer(
                            self.model_name,
                            device=self.device,
                            local_files_only=True,
                        )
                    except RuntimeError:
                        if self.device != "cuda":
                            raise
                        logger.warning(
                            "CUDA model initialization failed; falling back to CPU."
                        )
                        self.device = "cpu"
                        cache_key = (self.model_name, self.device)
                        self._embedder = _EMBEDDER_CACHE.get(cache_key)
                        if self._embedder is None:
                            self._embedder = SentenceTransformer(
                                self.model_name,
                                device=self.device,
                                local_files_only=True,
                            )
                    _EMBEDDER_CACHE[cache_key] = self._embedder
        return self._embedder

    def _encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dimension or 0), dtype="float32")
        model = self._get_embedder()
        is_cuda = str(getattr(model, "device", "")).startswith("cuda")
        try:
            if is_cuda:
                with GPU_INFERENCE_LOCK:
                    embeddings = model.encode(texts, convert_to_numpy=True)
            else:
                embeddings = model.encode(texts, convert_to_numpy=True)
        except RuntimeError:
            if not is_cuda:
                raise
            logger.warning("CUDA embedding failed; retrying with the CPU model.")
            model.to("cpu")
            self.device = "cpu"
            with _EMBEDDER_CACHE_LOCK:
                _EMBEDDER_CACHE[(self.model_name, self.device)] = model
            embeddings = model.encode(texts, convert_to_numpy=True)

        vectors = np.asarray(embeddings, dtype="float32")
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if self._dimension is not None and vectors.shape[1] != self._dimension:
            raise ValueError(
                f"Embedding dimension changed from {self._dimension} to {vectors.shape[1]}"
            )
        self._dimension = vectors.shape[1]
        faiss.normalize_L2(vectors)
        return vectors

    def _rebuild_index(self) -> None:
        if not self.chunks_metadata:
            self._index = None
            return
        texts = [
            f"{chunk['section']}: {chunk['content']}"
            for chunk in self.chunks_metadata
        ]
        vectors = self._encode(texts)
        self._index = faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)

    def _persist(self) -> None:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        metadata_fd, metadata_temp = tempfile.mkstemp(
            prefix="chunks_metadata_", suffix=".json", dir=str(self.store_dir)
        )
        os.close(metadata_fd)
        index_fd, index_temp = tempfile.mkstemp(
            prefix="faiss_dense_", suffix=".index", dir=str(self.store_dir)
        )
        os.close(index_fd)
        model_fd, model_temp = tempfile.mkstemp(
            prefix="embedding_model_", suffix=".txt", dir=str(self.store_dir)
        )
        os.close(model_fd)
        try:
            with open(metadata_temp, "w", encoding="utf-8") as file:
                json.dump(self.chunks_metadata, file, ensure_ascii=False, indent=2)
            with open(model_temp, "w", encoding="utf-8") as file:
                file.write(self.model_name)
            faiss.write_index(self._index, index_temp)
            os.replace(metadata_temp, self.metadata_path)
            os.replace(index_temp, self.faiss_path)
            os.replace(model_temp, self.model_path)
        finally:
            for temp_path in (metadata_temp, index_temp, model_temp):
                if os.path.exists(temp_path):
                    os.unlink(temp_path)

    def add_chunks(self, chunks: List[Mapping[str, Any]]) -> int:
        if not isinstance(chunks, list):
            raise TypeError("chunks must be a list")
        canonical_chunks = [self._canonical_chunk(chunk) for chunk in chunks]
        with self._lock:
            existing_by_id = {
                chunk["chunk_id"]: chunk for chunk in self.chunks_metadata
            }
            new_chunks = []
            for chunk in canonical_chunks:
                current = existing_by_id.get(chunk["chunk_id"])
                if current is None:
                    new_chunks.append(chunk)
                    existing_by_id[chunk["chunk_id"]] = chunk
                elif current != chunk:
                    raise ValueError(
                        f"chunk_id {chunk['chunk_id']!r} already identifies different metadata"
                    )
            if not new_chunks:
                return 0

            texts = [
                f"{chunk['section']}: {chunk['content']}"
                for chunk in new_chunks
            ]
            vectors = self._encode(texts)
            if self._index is None:
                self._index = faiss.IndexFlatIP(vectors.shape[1])
            if self._index.d != vectors.shape[1]:
                raise ValueError(
                    f"FAISS dimension {self._index.d} does not match embeddings "
                    f"dimension {vectors.shape[1]}"
                )
            previous_index = (
                faiss.clone_index(self._index) if self._index is not None else None
            )
            previous_count = len(self.chunks_metadata)
            self._index.add(vectors)
            self.chunks_metadata.extend(new_chunks)
            try:
                self._persist()
            except Exception:
                self._index = previous_index
                del self.chunks_metadata[previous_count:]
                raise
            return len(new_chunks)

    def search_dense(
        self,
        query: str,
        patient_id: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        if top_k <= 0 or not self.chunks_metadata:
            return []
        if not patient_id:
            raise ValueError("patient_id must be a non-empty string")
        with self._lock:
            query_vector = self._encode([query])
            scores, indices = self._index.search(
                query_vector, len(self.chunks_metadata)
            )
            results = []
            for score, index in zip(scores[0], indices[0]):
                if index < 0:
                    continue
                chunk = self.chunks_metadata[int(index)]
                if chunk["patient_id"] != patient_id:
                    continue
                results.append(self._result(chunk, float(score), "dense"))
                if len(results) >= top_k:
                    break
            return self._rank(results)

    def search_sparse(
        self,
        query: str,
        patient_id: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        if top_k <= 0 or not self.chunks_metadata:
            return []
        if not patient_id:
            raise ValueError("patient_id must be a non-empty string")
        query_tokens = clinical_tokenize(query)
        if not query_tokens:
            return []
        with self._lock:
            corpus = [
                clinical_tokenize(f"{chunk['section']}: {chunk['content']}")
                for chunk in self.chunks_metadata
            ]
            bm25 = BM25Okapi(corpus)
            scores = bm25.get_scores(query_tokens)
            query_terms = set(query_tokens)
            matching = [
                (index, float(score))
                for index, (chunk, tokens, score) in enumerate(
                    zip(self.chunks_metadata, corpus, scores)
                )
                if chunk["patient_id"] == patient_id
                and query_terms.intersection(tokens)
            ]
            matching.sort(key=lambda item: (-item[1], item[0]))
            results = [
                self._result(self.chunks_metadata[index], score, "sparse")
                for index, score in matching[:top_k]
            ]
            return self._rank(results)

    @staticmethod
    def _result(
        chunk: Dict[str, Any],
        score: float,
        branch: str,
    ) -> Dict[str, Any]:
        return {
            "chunk_id": chunk["chunk_id"],
            "patient_id": chunk["patient_id"],
            "section": chunk["section"],
            "content": chunk["content"],
            "score": score,
            "branch": branch,
            "chunk": chunk,
        }

    @staticmethod
    def _rank(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        for rank, result in enumerate(results, 1):
            result["rank"] = rank
        return results

    def search_dual_branch(
        self,
        query: str,
        patient_id: str,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        dense_results = self.search_dense(query, patient_id, top_k)
        sparse_results = self.search_sparse(query, patient_id, top_k)
        candidates: Dict[str, Dict[str, Any]] = {}
        for branch_results, branch in (
            (dense_results, "dense"),
            (sparse_results, "sparse"),
        ):
            for result in branch_results:
                chunk_id = result["chunk_id"]
                candidate = candidates.setdefault(
                    chunk_id,
                    {
                        **result,
                        "sources": [],
                        "dense_score": None,
                        "sparse_score": None,
                        "rrf_score": 0.0,
                    },
                )
                candidate["sources"].append(branch)
                candidate[f"{branch}_score"] = result["score"]
                candidate["rrf_score"] += 1.0 / (60 + result["rank"])
        merged = sorted(
            candidates.values(),
            key=lambda result: result["rrf_score"],
            reverse=True,
        )
        return {
            "dense_results": dense_results,
            "sparse_results": sparse_results,
            "merged_candidates": merged[: max(top_k, 0) * 2],
        }


def get_default_dual_branch_index(
    model_name: str = "all-MiniLM-L6-v2",
    device: str = "cpu",
) -> ParallelDualBranchIndex:
    """Return a process-wide index backed by the canonical rag_store directory."""
    cache_key = (model_name, device)
    with _DEFAULT_INSTANCES_LOCK:
        if cache_key not in _DEFAULT_INSTANCES:
            _DEFAULT_INSTANCES[cache_key] = ParallelDualBranchIndex(
                model_name=model_name,
                device=device,
            )
        return _DEFAULT_INSTANCES[cache_key]
