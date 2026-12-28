import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np
import requests

from main.ana_master_pipeline import node_tier3_hybrid_rag, query_patient_history
from tier3_rag.dual_branch_index import ParallelDualBranchIndex, clinical_tokenize
from tier3_rag.rag_evaluator import (
    generate_synthetic_clinical_qa_dataset,
    run_ragas_evaluation,
)
from tier3_rag.temporal_rag_engine import (
    LocalAnswerModelUnavailableError,
    TemporalHybridRAGEngine,
    calculate_decay_weight,
)


class _FakeEmbedder:
    device = "cpu"

    def __init__(self, _model_name, device="cpu", local_files_only=True):
        self.device = device

    def encode(self, texts, convert_to_numpy=True):
        vectors = []
        for text in texts:
            vector = np.zeros(16, dtype="float32")
            for token in clinical_tokenize(text):
                vector[sum(token.encode("utf-8")) % len(vector)] += 1
            vectors.append(vector)
        return np.asarray(vectors, dtype="float32")


class TestTemporalHybridRAG(unittest.TestCase):
    def _engine(self, store_dir, cross_encoder_fn):
        embedder_patch = patch(
            "tier3_rag.dual_branch_index.SentenceTransformer",
            _FakeEmbedder,
        )
        embedder_patch.start()
        self.addCleanup(embedder_patch.stop)
        index = ParallelDualBranchIndex(
            model_name="test-temporal-embedder",
            store_dir=store_dir,
            device="cpu",
        )
        return TemporalHybridRAGEngine(
            dual_branch_index=index,
            cross_encoder_fn=cross_encoder_fn,
        )

    def test_ten_minute_vitals_beat_48_hour_vitals_with_negative_logits(self):
        reference_time = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
        chunks = [
            {
                "chunk_id": "baseline",
                "patient_id": "MRN48291",
                "section": "VITAL SIGNS",
                "content": "BP 118/76, HR 78.",
                "timestamp_utc": (
                    reference_time - timedelta(hours=48)
                ).isoformat().replace("+00:00", "Z"),
            },
            {
                "chunk_id": "acute",
                "patient_id": "MRN48291",
                "section": "VITAL SIGNS",
                "content": "BP 165/95, HR 135.",
                "timestamp_utc": (
                    reference_time - timedelta(minutes=10)
                ).isoformat().replace("+00:00", "Z"),
            },
        ]
        with tempfile.TemporaryDirectory() as store_dir:
            engine = self._engine(
                store_dir,
                lambda pairs: [-0.75] * len(pairs),
            )
            engine.dual_branch_index.add_chunks(chunks)
            output = engine.retrieve_ranked_context(
                "latest vital signs blood pressure and heart rate",
                "MRN48291",
                top_k=2,
                reference_time_utc=reference_time,
            )

        self.assertEqual(output["results"][0]["chunk_id"], "acute")
        self.assertLess(output["results"][0]["ce_score"], 0)
        self.assertLess(output["results"][0]["ce_norm"], 0.5)
        self.assertEqual(output["results"][0]["decay_weight"], calculate_decay_weight(1 / 6))
        self.assertEqual(output["patient_id"], "MRN48291")
        self.assertGreaterEqual(output["latency_ms"], 0.0)

    def test_twelve_hour_half_life_is_exactly_one_half(self):
        self.assertAlmostEqual(calculate_decay_weight(12.0), 0.5, delta=1e-6)

    def test_patient_isolation_and_hitl_indexing_gate(self):
        reference_time = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as store_dir:
            engine = self._engine(
                store_dir,
                lambda pairs: [-0.25] * len(pairs),
            )
            engine.dual_branch_index.add_chunks(
                [
                    {
                        "chunk_id": "mrn-1",
                        "patient_id": "MRN48291",
                        "section": "VITAL SIGNS",
                        "content": "BP 165/95, HR 135.",
                        "timestamp_utc": reference_time.isoformat().replace(
                            "+00:00", "Z"
                        ),
                    },
                    {
                        "chunk_id": "mrn-2",
                        "patient_id": "MRN48292",
                        "section": "VITAL SIGNS",
                        "content": "BP 120/80, HR 72.",
                        "timestamp_utc": reference_time.isoformat().replace(
                            "+00:00", "Z"
                        ),
                    },
                ]
            )
            result = engine.retrieve_ranked_context(
                "blood pressure",
                "MRN48291",
                reference_time_utc=reference_time,
            )
            other_patient = engine.retrieve_ranked_context(
                "BP 165/95",
                "MRN48292",
                reference_time_utc=reference_time,
            )
            self.assertTrue(
                all(
                    item["chunk_id"] != "mrn-2"
                    for item in result["results"]
                )
            )
            self.assertEqual(
                {item["chunk_id"] for item in other_patient["results"]},
                {"mrn-2"},
            )

        draft = {
            "hitl_approved": False,
            "patient_id": "MRN48291",
            "dart_note": {"data": [{"text": "Unreviewed draft."}]},
        }
        with patch("main.ana_master_pipeline.run_hybrid_search") as search:
            with self.assertRaisesRegex(RuntimeError, "HITL approval"):
                node_tier3_hybrid_rag(draft)
            search.assert_not_called()

            draft.update(
                hitl_approved=True,
                hitl_timestamp=reference_time.isoformat().replace(
                    "+00:00", "Z"
                ),
            )
            search.return_value = {"results": [], "latency_ms": 1.0}
            indexed = node_tier3_hybrid_rag(draft)
        self.assertEqual(indexed["clinical_chunks"][0]["section"], "DART_DATA")
        self.assertEqual(indexed["clinical_chunks"][0]["patient_id"], "MRN48291")

    def test_master_query_facade_normalizes_mrn_and_delegates(self):
        fake_engine = unittest.mock.Mock()
        fake_engine.answer_clinical_query.return_value = {
            "patient_id": "MRN48291",
            "query": "latest vitals",
            "answer": "No historical clinical records found for this patient.",
            "sources": [],
            "latency_ms": 1.0,
        }
        with patch(
            "main.ana_master_pipeline.get_default_temporal_rag_engine",
            return_value=fake_engine,
        ):
            result = query_patient_history("48291", "latest vitals", top_k=4)
        self.assertEqual(result["patient_id"], "MRN48291")
        fake_engine.answer_clinical_query.assert_called_once_with(
            query="latest vitals",
            patient_id="MRN48291",
            top_k=4,
        )

    def test_ollama_answer_requires_supported_facts_and_source_citation(self):
        timestamp = "2026-12-01T12:00:00Z"
        with tempfile.TemporaryDirectory() as store_dir:
            engine = self._engine(store_dir, lambda pairs: [0.5] * len(pairs))
            engine.dual_branch_index.add_chunks(
                [
                    {
                        "chunk_id": "grounding-check",
                        "patient_id": "MRN48291",
                        "section": "VITAL SIGNS",
                        "content": "BP 165/95, HR 135.",
                        "timestamp_utc": timestamp,
                    }
                ]
            )
            with patch.object(
                engine,
                "_answer_with_ollama",
                return_value=(
                    f"Chronic kidney disease is documented. "
                    f"VITAL SIGNS ({timestamp})."
                ),
            ):
                unsupported = engine.answer_clinical_query(
                    "latest vitals", "MRN48291"
                )
            with patch.object(
                engine,
                "_answer_with_ollama",
                return_value=(
                    f"VITAL SIGNS ({timestamp}): BP 165/95, HR 135."
                ),
            ):
                grounded = engine.answer_clinical_query(
                    "latest vitals", "MRN48291"
                )

        self.assertEqual(
            unsupported["answer"],
            f"VITAL SIGNS ({timestamp}): BP 165/95, HR 135.",
        )
        self.assertEqual(
            grounded["answer"],
            f"VITAL SIGNS ({timestamp}): BP 165/95, HR 135.",
        )

    def test_no_information_for_latest_bp_returns_only_latest_bp(self):
        older_bp = {
            "section": "VITAL SIGNS",
            "timestamp_utc": "2026-12-01T12:00:00Z",
            "content": "BP 165/95, HR 135.",
        }
        newer_bp = {
            "section": "VITAL SIGNS",
            "timestamp_utc": "2026-12-02T08:00:00Z",
            "content": "Blood pressure: 148/88 mmHg.",
        }
        unrelated_source = {
            "section": "DART DATA",
            "timestamp_utc": "2026-12-02T07:00:00Z",
            "content": "Patient reports dizziness.",
        }
        with tempfile.TemporaryDirectory() as store_dir:
            engine = self._engine(store_dir, lambda pairs: [0.5] * len(pairs))
            with patch.object(
                engine,
                "retrieve_ranked_context",
                return_value={
                    "results": [older_bp, newer_bp, unrelated_source],
                    "latency_ms": 1.0,
                },
            ), patch.object(
                engine,
                "_answer_with_ollama",
                return_value="No information available.",
            ):
                result = engine.answer_clinical_query(
                    "What was the last BP?", "MRN48291"
                )

        self.assertEqual(
            result["answer"],
            "Latest BP: 148/88 mmHg "
            "(VITAL SIGNS, 2026-12-02T08:00:00Z).",
        )
        self.assertNotIn("165/95", result["answer"])
        self.assertNotIn("dizziness", result["answer"])

    def test_verbose_answer_for_latest_bp_drops_other_vitals(self):
        source = {
            "section": "VITAL SIGNS",
            "timestamp_utc": "2026-12-01T12:00:00Z",
            "content": "BP 165/95, HR 135, SpO2 89%.",
        }
        verbose_answer = (
            "BP 165/95, HR 135, and SpO2 89% "
            "(VITAL SIGNS, 2026-12-01T12:00:00Z)."
        )
        with tempfile.TemporaryDirectory() as store_dir:
            engine = self._engine(store_dir, lambda pairs: [0.5] * len(pairs))
            with patch.object(
                engine,
                "retrieve_ranked_context",
                return_value={"results": [source], "latency_ms": 1.0},
            ), patch.object(
                engine,
                "_answer_with_ollama",
                return_value=verbose_answer,
            ):
                result = engine.answer_clinical_query(
                    "What is the latest BP?", "MRN48291"
                )

        self.assertEqual(
            result["answer"],
            "Latest BP: 165/95 mmHg (VITAL SIGNS, 2026-12-01T12:00:00Z).",
        )
        self.assertNotIn("HR", result["answer"])
        self.assertNotIn("SpO2", result["answer"])

    def test_no_information_for_latest_heart_rate_returns_only_heart_rate(self):
        source = {
            "section": "VITAL SIGNS",
            "timestamp_utc": "2026-12-01T12:00:00Z",
            "content": "BP 165/95, HR 135, SpO2 89%.",
        }
        with tempfile.TemporaryDirectory() as store_dir:
            engine = self._engine(store_dir, lambda pairs: [0.5] * len(pairs))
            with patch.object(
                engine,
                "retrieve_ranked_context",
                return_value={"results": [source], "latency_ms": 1.0},
            ), patch.object(
                engine,
                "_answer_with_ollama",
                return_value="No information available.",
            ):
                result = engine.answer_clinical_query(
                    "What is the latest heart rate?", "MRN48291"
                )

        self.assertEqual(
            result["answer"],
            "Latest Heart rate: 135 bpm "
            "(VITAL SIGNS, 2026-12-01T12:00:00Z).",
        )
        self.assertNotIn("165/95", result["answer"])
        self.assertNotIn("SpO2", result["answer"])

    def test_unmatched_question_does_not_fall_back_to_unrelated_ranked_source(self):
        source = {
            "section": "VITAL SIGNS",
            "timestamp_utc": "2026-12-01T12:00:00Z",
            "content": "BP 165/95, HR 135.",
        }
        with tempfile.TemporaryDirectory() as store_dir:
            engine = self._engine(store_dir, lambda pairs: [0.5] * len(pairs))
            with patch.object(
                engine,
                "retrieve_ranked_context",
                return_value={"results": [source], "latency_ms": 1.0},
            ), patch.object(
                engine,
                "_answer_with_ollama",
                return_value="No information available.",
            ):
                result = engine.answer_clinical_query(
                    "Does this patient have allergies?", "MRN48291"
                )

        self.assertEqual(result["answer"], "No information available.")

    def test_ollama_prompt_limits_answers_to_top_k_and_requires_exact_no_info(self):
        source = {
            "section": "VITAL SIGNS",
            "timestamp_utc": "2026-12-01T12:00:00Z",
            "content": "BP 165/95, HR 135.",
        }
        response = unittest.mock.Mock()
        response.json.return_value = {
            "message": {"content": "No information available."}
        }
        with tempfile.TemporaryDirectory() as store_dir:
            engine = self._engine(store_dir, lambda pairs: [0.5] * len(pairs))
            with patch(
                "tier3_rag.temporal_rag_engine.requests.post",
                return_value=response,
            ) as post:
                answer = engine._answer_with_ollama("allergy history", [source])

        payload = post.call_args.kwargs["json"]
        system_prompt = payload["messages"][0]["content"]
        self.assertEqual(
            payload["options"],
            {"temperature": 0.0, "num_predict": 64},
        )
        self.assertIn("retrieved top-K records", system_prompt)
        self.assertIn("do not use outside knowledge", system_prompt)
        self.assertIn(
            "VITAL SIGNS (2026-12-01T12:00:00Z): <answer>",
            system_prompt,
        )
        self.assertIn("one concise sentence", system_prompt)
        self.assertIn("Do not summarize the history", system_prompt)
        self.assertIn("respond with exactly: No information available.", system_prompt)
        self.assertIn(source["content"], payload["messages"][1]["content"])
        self.assertEqual(answer, "No information available.")
        self.assertTrue(engine._is_grounded_answer(answer, [source]))

    def test_empty_retrieval_returns_exact_no_information_and_records_query(self):
        with tempfile.TemporaryDirectory() as store_dir:
            engine = self._engine(store_dir, lambda pairs: [])
            result = engine.answer_clinical_query(
                "allergy history", "MRN48291", top_k=2
            )

        self.assertEqual(result["query"], "allergy history")
        self.assertEqual(result["answer"], "No information available.")
        self.assertEqual(result["sources"], [])

    def test_llm_failure_is_not_returned_as_an_extractive_answer(self):
        source = {
            "section": "VITAL SIGNS",
            "timestamp_utc": "2026-12-01T12:00:00Z",
            "content": "BP 165/95, HR 135.",
        }
        with tempfile.TemporaryDirectory() as store_dir:
            engine = self._engine(store_dir, lambda pairs: [0.5] * len(pairs))
            with patch.object(
                engine,
                "retrieve_ranked_context",
                return_value={"results": [source], "latency_ms": 1.0},
            ), patch.object(engine, "_answer_with_ollama", return_value=None):
                with self.assertRaisesRegex(
                    LocalAnswerModelUnavailableError,
                    "local LLM",
                ):
                    engine.answer_clinical_query("allergy history", "MRN48291")

    def test_ollama_is_retried_after_becoming_unavailable(self):
        response = unittest.mock.Mock()
        response.json.return_value = {
            "message": {"content": "VITAL SIGNS (2026-12-01T12:00:00Z): BP 165/95."}
        }
        with tempfile.TemporaryDirectory() as store_dir:
            engine = self._engine(store_dir, lambda pairs: [0.5] * len(pairs))
            with patch(
                "tier3_rag.temporal_rag_engine.requests.post",
                side_effect=[
                    requests.ConnectionError("Ollama offline"),
                    response,
                ],
            ) as post:
                unavailable = engine._answer_with_ollama(
                    "latest vitals",
                    [
                        {
                            "section": "VITAL SIGNS",
                            "timestamp_utc": "2026-12-01T12:00:00Z",
                            "content": "BP 165/95.",
                        }
                    ],
                )
                recovered = engine._answer_with_ollama(
                    "latest vitals",
                    [
                        {
                            "section": "VITAL SIGNS",
                            "timestamp_utc": "2026-12-01T12:00:00Z",
                            "content": "BP 165/95.",
                        }
                    ],
                )

        self.assertIsNone(unavailable)
        self.assertEqual(
            recovered,
            "VITAL SIGNS (2026-12-01T12:00:00Z): BP 165/95.",
        )
        self.assertEqual(post.call_count, 2)

    def test_missing_ollama_model_reports_pull_command(self):
        response = unittest.mock.Mock()
        response.status_code = 404
        response.json.return_value = {
            "error": "model 'qwen2.5:7b' not found"
        }
        response.raise_for_status.side_effect = requests.HTTPError("404 Not Found")

        with tempfile.TemporaryDirectory() as store_dir:
            engine = self._engine(store_dir, lambda pairs: [0.5] * len(pairs))
            with patch(
                "tier3_rag.temporal_rag_engine.requests.post",
                return_value=response,
            ):
                with self.assertRaisesRegex(
                    LocalAnswerModelUnavailableError,
                    r"ollama pull qwen2\.5:7b",
                ):
                    engine._answer_with_ollama(
                        "latest vitals",
                        [
                            {
                                "section": "VITAL SIGNS",
                                "timestamp_utc": "2026-12-01T12:00:00Z",
                                "content": "BP 165/95.",
                            }
                        ],
                    )

    def test_synthetic_dataset_has_forty_complete_pairs(self):
        qa_pairs, documents = generate_synthetic_clinical_qa_dataset(40)
        self.assertEqual(len(qa_pairs), 40)
        self.assertGreaterEqual(len(documents), 40)
        self.assertTrue(
            all(
                {
                    "question",
                    "patient_id",
                    "ground_truth_answer",
                    "expected_section",
                    "expected_facts",
                }.issubset(item)
                for item in qa_pairs
            )
        )

    def test_forty_pair_evaluation_quality_and_latency(self):
        report = run_ragas_evaluation(num_pairs=40)
        self.assertEqual(report["num_pairs"], 40)
        self.assertGreaterEqual(report["context_precision"], 0.80)
        self.assertGreaterEqual(report["context_recall"], 0.85)
        self.assertGreaterEqual(report["factual_faithfulness"], 0.85)
        self.assertEqual(report["temporal_recency_pass_rate"], 1.0)
        self.assertLess(report["mean_query_latency_ms"], 300.0)
        self.assertGreaterEqual(report["p95_query_latency_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
