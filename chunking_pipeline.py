from tier3_rag.semantic_chunker import SemanticSectionChunker

def chunk_clinical_note(text):
    """Keep the original convenience API while using canonical section splitting."""
    return SemanticSectionChunker().chunk_clinical_document(
        text,
        patient_id="UNKNOWN",
    )

def run_semantic_chunking():
    print("Loading clinical dataset for Step 2.1 (Semantic Section Chunking)...")
    
    # Mock clinical text fallback if no external file is present
    sample_text = (
        "CHIEF COMPLAINT: Retro-sternal chest pain and shortness of breath.\n"
        "HISTORY OF PRESENT ILLNESS: Patient presented at 1400 hours with acute diaphoresis.\n"
        "VITAL SIGNS: Sinus tachycardia at 135 bpm, BP 165/95, SpO2 89% on room air.\n"
        "MEDICATIONS: Administered 0.4 mg sublingual nitroglycerin and 5000 unit Heparin bolus.\n"
        "LABORATORY RESULTS: Stat ECG shows ST-segment elevation in leads V2 through V4."
    )
    
    # Execute semantic section chunking
    chunks = chunk_clinical_note(sample_text)
    
    print("\n--- Semantic Chunks Extracted ---")
    for idx, chunk in enumerate(chunks, 1):
        print(f"\n[Chunk {idx}] Section: {chunk['section']}")
        print(f"Content: {chunk['content']}")
        print("-" * 50)
        
    print(f"\nSuccessfully created {len(chunks)} semantic section chunks!")

if __name__ == "__main__":
    run_semantic_chunking()