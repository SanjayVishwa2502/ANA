import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tier3_rag.dual_branch_index import (
    ParallelDualBranchIndex,
    clinical_tokenize,
)
from tier3_rag.semantic_chunker import (
    SemanticSectionChunker,
    load_mimic_records,
)
from main.ana_master_pipeline import node_tier3_hybrid_rag


class _FakeEmbedder:
    device = "cpu"

    def __init__(self, _model_name, device="cpu", local_files_only=True):
        self.device = device

    def encode(self, texts, convert_to_numpy=True):
        vectors = []
        for text in texts:
            vector = np.zeros(8, dtype="float32")
            for token in clinical_tokenize(text):
                vector[sum(token.encode("utf-8")) % len(vector)] += 1
            vectors.append(vector)
        return np.asarray(vectors, dtype="float32")


class TestSemanticSectionChunker(unittest.TestCase):
    def test_clinical_headers_split_without_splitting_values(self):
        text = (
            "vItAlS - HR 72, BP 165/95, SpO2 97%.\n"
            "lAbOrAtOrY results: ST-segment elevation in leads V2-V4.\n"
            "MEDICATIONS: 0.4 mg nitroglycerin and 5000 unit heparin.\n"
            "Past Medical History: Hypertension."
        )
        chunks = SemanticSectionChunker().chunk_clinical_document(
            text,
            patient_id="MRN48291",
            timestamp_utc="2026-12-01T10:00:00Z",
        )

        self.assertEqual(
            [chunk["section"] for chunk in chunks],
            [
                "VITAL SIGNS",
                "LABORATORY RESULTS",
                "MEDICATIONS",
                "PAST HISTORY",
            ],
        )
        self.assertIn("165/95", chunks[0]["content"])
        self.assertIn("0.4 mg", chunks[2]["content"])
        self.assertIn("5000 unit", chunks[2]["content"])
        self.assertIn("V2-V4", chunks[1]["content"])
        self.assertTrue(all(chunk["patient_id"] == "MRN48291" for chunk in chunks))
        self.assertTrue(all(chunk["chunk_id"] for chunk in chunks))

    def test_remaining_header_aliases_normalize_to_canonical_sections(self):
        chunks = SemanticSectionChunker().chunk_clinical_document(
            "chief complaint: Chest pain.\n"
            "HPI - Pain began this morning.\n"
            "physical exam: Alert and oriented.\n"
            "ASSESSMENT: Stable.\n"
            "Discharge Summary: Follow up with primary care.",
            patient_id="MRN48291",
        )
        self.assertEqual(
            [chunk["section"] for chunk in chunks],
            [
                "CHIEF COMPLAINT",
                "HISTORY OF PRESENT ILLNESS",
                "PHYSICAL EXAMINATION",
                "ASSESSMENT AND PLAN",
                "DISCHARGE DIAGNOSIS",
            ],
        )

    def test_approved_dart_and_flowsheet_are_semantically_chunked(self):
        payload = {
            "data": [{"text": "Patient reports chest pain."}],
            "action": [{"text": "Administered 0.4 mg nitroglycerin."}],
            "response": [{"text": "Pain improved."}],
            "teaching": [{"text": "Reviewed return precautions."}],
            "flowsheet_vitals": {
                "bp_systolic_mmhg": {"value": 165},
                "bp_diastolic_mmhg": {"value": 95},
                "heart_rate_bpm": {"value": 88},
                "spo2_percent": {"value": 97},
                "respiratory_rate_bpm": {"value": 18},
                "temperature_celsius": {"value": 36.8},
            },
        }
        chunks = SemanticSectionChunker().chunk_approved_dart_note(
            payload,
            patient_id="MRN48291",
            timestamp_utc="2026-12-01T10:00:00Z",
        )

        self.assertEqual(
            [chunk["section"] for chunk in chunks],
            [
                "DART_DATA",
                "DART_ACTION",
                "DART_RESPONSE",
                "DART_TEACHING",
                "FLOWSHEET_VITALS",
            ],
        )
        self.assertIn("BP: 165/95 mmHg", chunks[-1]["content"])
        self.assertIn("HR: 88bpm", chunks[-1]["content"])
        self.assertIn("SpO2: 97%", chunks[-1]["content"])
        self.assertIn("RR: 18/min", chunks[-1]["content"])
        self.assertIn("Temp: 36.8°C", chunks[-1]["content"])
        self.assertTrue(
            all(chunk["source_type"] == "APPROVED_DART" for chunk in chunks)
        )
        self.assertTrue(
            all(
                chunk["timestamp_utc"] == "2026-12-01T10:00:00Z"
                for chunk in chunks
            )
        )

    def test_missing_optional_mimic_file_returns_no_chunks(self):
        self.assertEqual(load_mimic_records("missing-mimic-records.csv"), [])


class TestParallelDualBranchIndex(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.embedder_patch = patch(
            "tier3_rag.dual_branch_index.SentenceTransformer",
            _FakeEmbedder,
        )
        self.embedder_patch.start()
        self.addCleanup(self.embedder_patch.stop)
        self.addCleanup(self.temp_dir.cleanup)
        self.store = ParallelDualBranchIndex(
            model_name="test-fake-embedder",
            store_dir=self.temp_dir.name,
        )

    def test_dense_sparse_share_persistent_ordered_chunk_corpus(self):
        chunks = [
            {
                "chunk_id": "dose",
                "patient_id": "MRN48291",
                "section": "MEDICATIONS",
                "content": "Administered 0.4 mg nitroglycerin.",
            },
            {
                "chunk_id": "ecg",
                "patient_id": "MRN48291",
                "section": "LABORATORY RESULTS",
                "content": "ST-segment elevation in leads V2-V4.",
            },
            {
                "chunk_id": "other-patient",
                "patient_id": "MRN48292",
                "section": "MEDICATIONS",
                "content": "Administered 0.4 mg nitroglycerin.",
            },
        ]
        self.assertEqual(self.store.add_chunks(chunks), 3)

        dense = self.store.search_dense("chest pain treatment", "MRN48291", 3)
        sparse = self.store.search_sparse("0.4 mg nitroglycerin", "MRN48291", 3)
        self.assertEqual(self.store.faiss_index.ntotal, len(self.store.chunks_metadata))
        self.assertEqual(
            [chunk["chunk_id"] for chunk in self.store.chunks_metadata],
            ["dose", "ecg", "other-patient"],
        )
        self.assertEqual(sparse[0]["chunk_id"], "dose")
        self.assertTrue(all(result["patient_id"] == "MRN48291" for result in dense))
        self.assertTrue(all(result["patient_id"] == "MRN48291" for result in sparse))

        index_path = Path(self.temp_dir.name) / "faiss_dense.index"
        metadata_path = Path(self.temp_dir.name) / "chunks_metadata.json"
        model_path = Path(self.temp_dir.name) / "embedding_model.txt"
        self.assertTrue(index_path.is_file())
        self.assertTrue(metadata_path.is_file())
        self.assertEqual(
            model_path.read_text(encoding="utf-8"),
            "test-fake-embedder",
        )
        persisted = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.assertEqual([item["chunk_id"] for item in persisted], ["dose", "ecg", "other-patient"])

        reopened = ParallelDualBranchIndex(store_dir=self.temp_dir.name)
        self.assertEqual(reopened.faiss_index.ntotal, len(reopened.chunks_metadata))
        self.assertEqual(
            [item["chunk_id"] for item in reopened.search_sparse("V2 V4", "MRN48291")],
            ["ecg"],
        )

        clinical_model = ParallelDualBranchIndex(
            model_name="local-clinical-bi-encoder",
            store_dir=self.temp_dir.name,
        )
        self.assertEqual(clinical_model.faiss_index.ntotal, len(chunks))
        self.assertEqual(
            Path(self.temp_dir.name, "embedding_model.txt").read_text(
                encoding="utf-8"
            ),
            "local-clinical-bi-encoder",
        )

    def test_sparse_tokens_preserve_clinical_identifiers(self):
        tokens = clinical_tokenize(
            "0.4 mg 5000 unit 165/95 V2-V4 SpO2 MRN48291 "
            "<medical_record_number>"
        )
        self.assertIn("0.4", tokens)
        self.assertIn("5000", tokens)
        self.assertIn("165/95", tokens)
        self.assertIn("v2-v4", tokens)
        self.assertIn("spo2", tokens)
        self.assertIn("mrn48291", tokens)
        self.assertIn("<medical_record_number>", tokens)

    def test_dual_search_merges_exact_chunk_ids_and_isolates_patients(self):
        self.store.add_chunks(
            [
                {
                    "chunk_id": "patient-a",
                    "patient_id": "MRN48291",
                    "section": "LABORATORY RESULTS",
                    "content": "MRN48291: ST-segment elevation in leads V2 V4.",
                },
                {
                    "chunk_id": "patient-b",
                    "patient_id": "MRN48292",
                    "section": "LABORATORY RESULTS",
                    "content": "MRN48292: ST-segment elevation in leads V2 V4.",
                },
            ]
        )
        results = self.store.search_dual_branch("ST-segment V2 V4", "MRN48291", 2)

        self.assertTrue(results["dense_results"])
        self.assertEqual(results["sparse_results"][0]["chunk_id"], "patient-a")
        self.assertEqual(
            {result["chunk_id"] for result in results["merged_candidates"]},
            {"patient-a"},
        )
        self.assertEqual(
            self.store.search_sparse("MRN48291", "MRN48292"),
            [],
        )
        self.assertEqual(
            self.store.search_sparse("MRN48291", "MRN48291")[0]["chunk_id"],
            "patient-a",
        )
        self.assertEqual(
            self.store.search_sparse("MRN48292", "MRN48291"),
            [],
        )


class TestDenseClinicalParaphrase(unittest.TestCase):
    def test_local_biencoder_retrieves_paraphrased_medication_query(self):
        chunks = [
            {
                "chunk_id": "medication",
                "patient_id": "MRN_TEST",
                "section": "MEDICATIONS",
                "content": (
                    "Administered 0.4 mg sublingual nitroglycerin for acute angina."
                ),
            },
            {
                "chunk_id": "vitals",
                "patient_id": "MRN_TEST",
                "section": "VITAL SIGNS",
                "content": (
                    "Blood pressure 165/95 mmHg and oxygen saturation 89 percent."
                ),
            },
        ]
        with tempfile.TemporaryDirectory() as store_dir:
            store = ParallelDualBranchIndex(store_dir=store_dir)
            store.add_chunks(chunks)
            results = store.search_dense(
                "What medicine was given to relieve cardiac discomfort?",
                "MRN_TEST",
                top_k=2,
            )

        self.assertEqual(results[0]["chunk_id"], "medication")


class TestHITLIndexGate(unittest.TestCase):
    def test_only_approved_payload_reaches_dual_branch_indexing(self):
        state = {
            "hitl_approved": False,
            "patient_id": "MRN48291",
            "dart_note": {},
        }
        with patch("main.ana_master_pipeline.run_hybrid_search") as hybrid_search:
            with self.assertRaisesRegex(RuntimeError, "HITL approval"):
                node_tier3_hybrid_rag(state)
            hybrid_search.assert_not_called()

            state.update(
                hitl_approved=True,
                hitl_timestamp="2026-12-01T10:00:00Z",
                dart_note={
                    "data": [{"text": "Patient reports chest pain."}],
                    "action": [],
                    "response": [],
                    "teaching": [],
                    "flowsheet_vitals": {},
                },
            )
            hybrid_search.return_value = {"results": []}
            result = node_tier3_hybrid_rag(state)

        self.assertEqual(result["clinical_chunks"][0]["section"], "DART_DATA")
        self.assertEqual(result["clinical_chunks"][0]["patient_id"], "MRN48291")
        self.assertEqual(hybrid_search.call_args.kwargs["patient_id"], "MRN48291")
        self.assertEqual(
            hybrid_search.call_args.kwargs["chunks"],
            result["clinical_chunks"],
        )


if __name__ == "__main__":
    unittest.main()
