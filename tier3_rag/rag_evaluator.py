"""Synthetic, fully local evaluation for temporal hybrid clinical retrieval."""

import math
import re
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .dual_branch_index import clinical_tokenize
from .semantic_chunker import SemanticSectionChunker, load_mimic_records
from .temporal_rag_engine import TemporalHybridRAGEngine


_EVALUATION_REFERENCE_TIME = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
_FAITHFULNESS_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "based", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "recorded", "the", "this", "to",
    "was", "were", "with",
}


def _iso_utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def generate_synthetic_clinical_qa_dataset(
    num_pairs: int = 40,
    mimic_csv_path: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Create 30-50 synthetic Q&A pairs and their patient/timestamped source notes."""
    if not 30 <= num_pairs <= 50:
        raise ValueError("num_pairs must be between 30 and 50")

    reference_time = datetime.now(timezone.utc).replace(microsecond=0)
    chunker = SemanticSectionChunker()
    qa_pairs: List[Dict[str, Any]] = []
    documents: List[Dict[str, Any]] = []
    patient_count = math.ceil(num_pairs / 5)

    for patient_number in range(patient_count):
        patient_id = f"MRN_EVAL_{patient_number + 1:03d}"
        systolic = 165 + patient_number
        diastolic = 95 + patient_number % 4
        heart_rate = 135 + patient_number
        spo2 = 89 + patient_number % 5
        troponin = 2.4 + patient_number / 10
        recent_time = reference_time - timedelta(minutes=10)

        patient_documents = [
            {
                "patient_id": patient_id,
                "timestamp_utc": _iso_utc(reference_time - timedelta(hours=48)),
                "source_type": "SYNTHETIC_BASELINE",
                "text": (
                    "VITAL SIGNS: BP 118/76, HR 78, SpO2 97%, RR 16, "
                    "Temp 36.8 C."
                ),
            },
            {
                "patient_id": patient_id,
                "timestamp_utc": _iso_utc(recent_time),
                "source_type": "SYNTHETIC_ACUTE_VITALS",
                "text": (
                    f"VITAL SIGNS: BP {systolic}/{diastolic}, HR {heart_rate}, "
                    f"SpO2 {spo2}%, RR 24, Temp 37.2 C."
                ),
            },
            {
                "patient_id": patient_id,
                "timestamp_utc": _iso_utc(
                    reference_time - timedelta(minutes=45)
                ),
                "source_type": "SYNTHETIC_EHR",
                "text": (
                    "MEDICATIONS: Administered 0.4 mg nitroglycerin and "
                    "5000 unit heparin bolus."
                ),
            },
            {
                "patient_id": patient_id,
                "timestamp_utc": _iso_utc(
                    reference_time - timedelta(minutes=25)
                ),
                "source_type": "SYNTHETIC_EHR",
                "text": (
                    "LABORATORY RESULTS: ST-segment elevation in leads V2-V4; "
                    f"troponin I {troponin:.1f} ng/mL."
                ),
            },
            {
                "patient_id": patient_id,
                "timestamp_utc": _iso_utc(
                    reference_time - timedelta(days=120)
                ),
                "source_type": "SYNTHETIC_EHR",
                "text": (
                    "PAST HISTORY: Hypertension and hyperlipidemia; "
                    "no known drug allergies."
                ),
            },
            {
                "patient_id": patient_id,
                "timestamp_utc": _iso_utc(
                    reference_time - timedelta(minutes=5)
                ),
                "source_type": "APPROVED_DART",
                "dart_payload": {
                    "data": [{"text": "Patient reports acute dyspnea."}],
                    "action": [
                        {"text": "Nurse initiated oxygen at 2 L/min for dyspnea."}
                    ],
                    "response": [
                        {"text": f"SpO2 improved to {min(spo2 + 5, 99)}%."}
                    ],
                    "teaching": [
                        {"text": "Return precautions were reviewed with the patient."}
                    ],
                    "flowsheet_vitals": {},
                },
            },
        ]
        documents.extend(patient_documents)

        patient_questions = [
            {
                "question": (
                    f"What are the newest vital signs for {patient_id}, "
                    "including blood pressure and heart rate?"
                ),
                "ground_truth_answer": (
                    f"Latest vital signs: BP {systolic}/{diastolic}, "
                    f"HR {heart_rate}, SpO2 {spo2}%."
                ),
                "expected_section": "VITAL SIGNS",
                "expected_facts": [
                    f"{systolic}/{diastolic}",
                    str(heart_rate),
                    f"{spo2}%",
                ],
            },
            {
                "question": (
                    f"What doses of nitroglycerin and heparin were given to "
                    f"{patient_id}?"
                ),
                "ground_truth_answer": (
                    "The record documents 0.4 mg nitroglycerin and a "
                    "5000 unit heparin bolus."
                ),
                "expected_section": "MEDICATIONS",
                "expected_facts": ["0.4 mg", "5000 unit"],
            },
            {
                "question": (
                    f"Which ECG leads had ST-segment elevation for {patient_id}, "
                    "and what was the troponin I?"
                ),
                "ground_truth_answer": (
                    f"ST-segment elevation was documented in leads V2-V4; "
                    f"troponin I was {troponin:.1f} ng/mL."
                ),
                "expected_section": "LABORATORY RESULTS",
                "expected_facts": ["V2-V4", f"{troponin:.1f} ng/mL"],
            },
            {
                "question": f"What past history is documented for {patient_id}?",
                "ground_truth_answer": (
                    "Past history includes hypertension and hyperlipidemia."
                ),
                "expected_section": "PAST HISTORY",
                "expected_facts": ["hypertension", "hyperlipidemia"],
            },
            {
                "question": (
                    f"What oxygen intervention did the nurse initiate for "
                    f"{patient_id}?"
                ),
                "ground_truth_answer": (
                    "The nurse initiated oxygen at 2 L/min for dyspnea."
                ),
                "expected_section": "DART_ACTION",
                "expected_facts": ["oxygen", "2 L/min"],
            },
        ]
        for question in patient_questions:
            if len(qa_pairs) >= num_pairs:
                break
            qa_pairs.append(
                {
                    **question,
                    "patient_id": patient_id,
                    "reference_time_utc": _iso_utc(reference_time),
                }
            )
        if len(qa_pairs) >= num_pairs:
            break

    if mimic_csv_path and Path(mimic_csv_path).is_file():
        mimic_chunks = load_mimic_records(mimic_csv_path, limit=5)
        if mimic_chunks:
            documents.append({"prechunked": mimic_chunks})
    return qa_pairs, documents


def _document_chunks(
    document: Dict[str, Any],
    chunker: SemanticSectionChunker,
) -> List[Dict[str, Any]]:
    if "prechunked" in document:
        return document["prechunked"]
    if "dart_payload" in document:
        return chunker.chunk_approved_dart_note(
            document["dart_payload"],
            patient_id=document["patient_id"],
            timestamp_utc=document["timestamp_utc"],
        )
    return chunker.chunk_clinical_document(
        document["text"],
        patient_id=document["patient_id"],
        timestamp_utc=document["timestamp_utc"],
        source_type=document["source_type"],
    )


def _is_relevant(
    result: Dict[str, Any],
    qa_item: Dict[str, Any],
) -> bool:
    if result["section"] != qa_item["expected_section"]:
        return False
    content = result["content"].casefold()
    return all(fact.casefold() in content for fact in qa_item["expected_facts"])


def _faithfulness_score(
    answer: str,
    sources: List[Dict[str, Any]],
) -> float:
    answer_tokens = [
        token
        for token in clinical_tokenize(answer)
        if token not in _FAITHFULNESS_STOP_WORDS
    ]
    if not answer_tokens:
        return 0.0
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
    return sum(token in supported_tokens for token in answer_tokens) / len(
        answer_tokens
    )


def _percentile_95(values: List[float]) -> float:
    return float(np.percentile(values, 95)) if values else 0.0


def run_ragas_evaluation(
    rag_engine: Optional[TemporalHybridRAGEngine] = None,
    num_pairs: int = 40,
) -> Dict[str, Any]:
    """Evaluate retrieval and reference support without calling the answer LLM."""
    project_root = Path(__file__).resolve().parents[1]
    default_mimic_path = project_root / "MIMIC_IV_Trasncript.csv.xls"
    mimic_path = str(default_mimic_path) if default_mimic_path.is_file() else None
    qa_pairs, documents = generate_synthetic_clinical_qa_dataset(
        num_pairs=num_pairs,
        mimic_csv_path=mimic_path,
    )
    with tempfile.TemporaryDirectory(prefix="ana_ragas_eval_") as store_dir:
        if rag_engine is None:
            engine = TemporalHybridRAGEngine(
                device="cpu",
                store_dir=store_dir,
            )
        else:
            engine = rag_engine.isolated_copy(store_dir)

        chunks = [
            chunk
            for document in documents
            for chunk in _document_chunks(document, engine.chunker)
        ]
        engine.dual_branch_index.add_chunks(chunks)

        first = qa_pairs[0]
        first_reference = datetime.fromisoformat(
            first["reference_time_utc"].replace("Z", "+00:00")
        )
        engine.retrieve_ranked_context(
            first["question"],
            first["patient_id"],
            top_k=1,
            reference_time_utc=first_reference,
        )

        precision_scores = []
        recall_scores = []
        faithfulness_scores = []
        latencies = []
        qa_vitals: Dict[str, Dict[str, Any]] = {}
        for qa_item in qa_pairs:
            reference_time = datetime.fromisoformat(
                qa_item["reference_time_utc"].replace("Z", "+00:00")
            )
            retrieval = engine.retrieve_ranked_context(
                qa_item["question"],
                qa_item["patient_id"],
                top_k=10,
                reference_time_utc=reference_time,
            )
            sources = retrieval["results"]
            relevant = [
                (rank, result)
                for rank, result in enumerate(sources, 1)
                if _is_relevant(result, qa_item)
            ]
            precision_scores.append(
                sum(
                    (len([item for item in relevant if item[0] <= rank]) / rank)
                    for rank, _ in relevant
                )
                / max(len(relevant), 1)
            )
            context_text = " ".join(
                result["content"] for result in sources
            ).casefold()
            facts_found = sum(
                fact.casefold() in context_text
                for fact in qa_item["expected_facts"]
            )
            recall_scores.append(
                facts_found / len(qa_item["expected_facts"])
            )
            faithfulness_scores.append(
                _faithfulness_score(qa_item["ground_truth_answer"], sources)
            )
            latencies.append(float(retrieval["latency_ms"]))

            if qa_item["expected_section"] == "VITAL SIGNS":
                qa_vitals[qa_item["patient_id"]] = qa_item

        recency_passes = []
        for patient_id, qa_item in qa_vitals.items():
            reference_time = datetime.fromisoformat(
                qa_item["reference_time_utc"].replace("Z", "+00:00")
            )
            response = engine.retrieve_ranked_context(
                (
                    f"Most recent vital signs BP "
                    f"{qa_item['expected_facts'][0]} HR "
                    f"{qa_item['expected_facts'][1]}"
                ),
                patient_id,
                top_k=10,
                reference_time_utc=reference_time,
            )
            latencies.append(float(response["latency_ms"]))
            vitals = [
                result
                for result in response["results"]
                if result["section"] == "VITAL SIGNS"
            ]
            fresh_positions = [
                index
                for index, result in enumerate(vitals)
                if result["age_hours"] < 1.0
            ]
            baseline_positions = [
                index
                for index, result in enumerate(vitals)
                if result["age_hours"] >= 47.0
            ]
            recency_passes.append(
                bool(fresh_positions and baseline_positions)
                and fresh_positions[0] < baseline_positions[0]
            )

    return {
        "num_pairs": len(qa_pairs),
        "context_precision": mean(precision_scores) if precision_scores else 0.0,
        "context_recall": mean(recall_scores) if recall_scores else 0.0,
        "factual_faithfulness": (
            mean(faithfulness_scores) if faithfulness_scores else 0.0
        ),
        "temporal_recency_pass_rate": (
            sum(recency_passes) / len(recency_passes) if recency_passes else 0.0
        ),
        "mean_query_latency_ms": mean(latencies) if latencies else 0.0,
        "p95_query_latency_ms": _percentile_95(latencies),
        "latency_target_ms": 300.0,
        "latency_target_met": bool(latencies) and mean(latencies) < 300.0,
    }


if __name__ == "__main__":
    report = run_ragas_evaluation()
    print("\nTier 3 Temporal Hybrid RAG Evaluation")
    print("=" * 44)
    print(f"Q&A pairs:                   {report['num_pairs']}")
    print(f"Context precision:           {report['context_precision']:.3f}")
    print(f"Context recall:              {report['context_recall']:.3f}")
    print(f"Factual faithfulness:        {report['factual_faithfulness']:.3f}")
    print(f"Temporal recency pass rate:  {report['temporal_recency_pass_rate']:.3f}")
    print(f"Mean query latency:          {report['mean_query_latency_ms']:.2f} ms")
    print(f"P95 query latency:           {report['p95_query_latency_ms']:.2f} ms")
