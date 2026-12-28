# Ambient Nursing Ally (ANA)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/Workflow-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)

**Ambient Nursing Ally (ANA)** is an academic prototype exploring multimodal
nursing documentation workflows. It combines audio, text, and visual-chart
ingestion with privacy filtering, structured DART note extraction, nurse review,
patient-scoped retrieval, mock FHIR services, and a tamper-evident audit ledger.

> **Prototype notice:** ANA is for research and demonstration only. It is not a
> medical device, a production EHR integration, or a substitute for clinical
> judgment. Do not use real patient information. The mock services and local
> access controls are not production security controls.

## What it does

- Captures audio or text and supports patient-context anchoring.
- Processes audio with voice activity detection and Whisper-based transcription.
- Redacts identifying information and structures notes into DART
  (Data, Action, Response, Teaching) and flowsheet fields.
- Pauses drafts for human review before downstream retrieval or persistence.
- Provides patient-scoped hybrid search over approved local notes.
- Demonstrates MCP/FHIR workflows with local mock services.
- Records audit metadata in a local hash-linked ledger and encrypts stored
  clinical payloads in a local vault.

## Architecture

```mermaid
flowchart LR
    A[Audio, text, or chart image] --> B[Patient context and Tier 1 ingestion]
    B --> C[Transcription and privacy filtering]
    C --> D[DART and flowsheet draft]
    D --> E{Nurse review}
    E -- Rejected --> F[Quarantine]
    E -- Approved --> G[Patient-scoped retrieval]
    G --> H[MCP and mock FHIR workflows]
    H --> I[Hash-linked audit ledger]
    H --> J[Encrypted local payload vault]
```

## Quick start

### Requirements

- Python 3.11 or newer
- Git
- Windows, macOS, or Linux

Some audio, NLP, and retrieval components may download model files the first
time they run. Visual extraction and local generative DART extraction can use
Ollama; the project also includes local fallback behavior for DART extraction.
The spaCy package does not include its English language model, so install the
PHI-redaction model separately as shown below.

### Windows PowerShell

From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python run_ana_ui.py
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080).

If PowerShell blocks virtual-environment activation, run the interpreter
directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m spacy download en_core_web_sm
.\.venv\Scripts\python.exe run_ana_ui.py
```

### macOS or Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python run_ana_ui.py
```

The web console defaults to `127.0.0.1:8080`. If that port is in use, choose
another before starting:

```powershell
$env:PORT = "8081"
python run_ana_ui.py
```

```bash
PORT=8081 python run_ana_ui.py
```

The app's built-in health endpoint is `http://127.0.0.1:8080/api/health`.

## Optional local services

The Flask app registers an in-process mock FHIR service, so the standalone
service is not required for the default workflow. To run the separate FastAPI
mock FHIR server:

```powershell
.\.venv\Scripts\python.exe mock_fhir_api.py
```

It listens on `http://127.0.0.1:8001`; interactive API documentation is at
`http://127.0.0.1:8001/docs`. To direct MCP requests to this service, set
`FHIR_BASE_URL` to `http://127.0.0.1:8001/fhir` before starting ANA.

Historical patient-history answers and optional local extraction use Ollama.
Install and start Ollama separately, then download the configured model
(`ollama pull qwen2.5:7b` by default; override it with `ANA_OLLAMA_MODEL`).
Without Ollama, DART extraction can use the project's local rule-based fallback,
but historical queries with matching records require the local answer model.

## Configuration

| Variable | Purpose | Default |
| --- | --- | --- |
| `PORT` | Flask web-console port | `8080` |
| `ANA_EDGE_KEY` | 64-character hexadecimal AES-256 key for the offline queue | A local `.edge_secret.key` is created when unset |
| `ANA_OLLAMA_MODEL` | Ollama model used for DART extraction | `qwen2.5:7b` |
| `FHIR_BASE_URL` | Optional standalone FHIR service URL | In-process mock service |

Set environment variables in the same terminal before launching the app. Never
commit actual credentials, encryption keys, patient data, or local application
state.

## Tests

Install the project's dependencies and the test runner, then run:

```bash
python -m pip install pytest
python -m pytest -q
```

To run one test module:

```bash
python -m pytest -q tests/test_master_pipeline.py
```

## Repository layout

```text
.
├── configs/              # Pipeline configuration
├── main/                 # Pipeline orchestration and patient sessions
├── tier1_perception/     # Audio, text, image, and offline ingestion
├── tier2_nlp/            # Redaction, DART, and flowsheet extraction
├── tier3_rag/            # Chunking, indexing, and hybrid retrieval
├── tier4_agentic/        # Agent state and MCP/FHIR integrations
├── tier4_orchestration/  # Nursing shift agent and mock FHIR store
├── tier5_security/       # Audit ledger and encrypted vault
├── web_ui/               # Flask application, static assets, and templates
├── tests/                # Automated tests
├── requirements.txt
└── run_ana_ui.py         # Web-console launcher
```

Local datasets, research documents, patient stores, indexes, encryption keys,
and ledger state are intentionally excluded from Git. The app creates or
populates some local state when it runs.

## Safety and privacy

Use synthetic or otherwise non-sensitive demonstration data only. Although the
prototype includes redaction, encryption, patient-scoped access checks, and
audit logging, these features have not established regulatory compliance or
production readiness. Review all generated documentation before use, and do
not connect this prototype to real clinical workflows.

## Academic project and license

ANA was developed as a final-year engineering capstone project. No `LICENSE`
file is currently included; add an appropriate license before distributing the
project for reuse.
