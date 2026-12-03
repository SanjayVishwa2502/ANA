/**
 * Ambient Nursing Ally (ANA) — Strict REST API Client
 * Adheres strictly to Pydantic extra="forbid" schemas and required auth headers.
 */

export function stripDataUriPrefix(value) {
  if (typeof value !== "string") return "";
  const idx = value.indexOf(";base64,");
  if (value.startsWith("data:") && idx !== -1) {
    return value.slice(idx + ";base64,".length);
  }
  return value.trim();
}

export class ApiError extends Error {
  constructor(status, code, detail, raw) {
    super(detail || `HTTP ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.code = code || "HTTP_ERROR";
    this.detail = detail;
    this.raw = raw;
  }
}

async function requestJson(url, { method = "GET", headers = {}, body = undefined } = {}) {
  const finalHeaders = { ...headers };
  const options = { method, headers: finalHeaders };

  if (body !== undefined) {
    finalHeaders["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }

  const response = await fetch(url, options);
  let data = null;
  const text = await response.text();
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { detail: text };
    }
  }

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    if (data && typeof data === "object") {
      if (typeof data.detail === "string") {
        detail = data.detail;
      } else if (Array.isArray(data.detail)) {
        detail = data.detail
          .map((item) => {
            const loc = Array.isArray(item.loc) ? item.loc.join(".") : "field";
            return `${loc}: ${item.msg || "invalid"}`;
          })
          .join("; ");
      } else if (typeof data.error === "string") {
        detail = data.error;
      } else if (Array.isArray(data.issue) && data.issue[0]?.diagnostics) {
        detail = data.issue[0].diagnostics;
      }
    }
    throw new ApiError(response.status, data?.code, detail, data);
  }

  return data;
}

export const anaApi = {
  health() {
    return requestJson("/api/health");
  },

  edgeStatus() {
    return requestJson("/api/edge/status");
  },

  anchorManual({ sessionId, nurseId, mrn, encounterType = "INPATIENT" }) {
    return requestJson("/api/session/anchor/manual", {
      method: "POST",
      body: {
        session_id: String(sessionId),
        nurse_id: String(nurseId),
        mrn: String(mrn).trim(),
        encounter_type: encounterType === "OUTPATIENT" ? "OUTPATIENT" : "INPATIENT",
      },
    });
  },

  anchorVerbal({ sessionId, nurseId, audioOrTranscript = null, audioBase64 = null }) {
    const body = {
      session_id: String(sessionId),
      nurse_id: String(nurseId),
    };
    if (audioBase64 !== null) {
      body.audio_base64 = stripDataUriPrefix(audioBase64);
    } else {
      body.audio_or_transcript = String(audioOrTranscript ?? "");
    }
    return requestJson("/api/session/anchor/verbal", {
      method: "POST",
      body,
    });
  },

  queueVision({ sessionId, nurseId, imageBase64, captureType = "AUTO" }) {
    return requestJson("/api/vision/queue", {
      method: "POST",
      body: {
        session_id: String(sessionId),
        nurse_id: String(nurseId),
        image_base64: stripDataUriPrefix(imageBase64),
        capture_type: captureType,
      },
    });
  },

  pollVisionJob({ jobId, nurseId }) {
    return requestJson(`/api/vision/jobs/${encodeURIComponent(jobId)}`, {
      method: "GET",
      headers: {
        "X-Nurse-Id": String(nurseId),
      },
    });
  },

  getSessionState({ sessionId, nurseId }) {
    return requestJson(`/api/session/${encodeURIComponent(sessionId)}/state`, {
      method: "GET",
      headers: {
        "X-Nurse-Id": String(nurseId),
      },
    });
  },

  ingestObservation({ sessionId, nurseId, audioOrText = null, audioBase64 = null }) {
    const body = {
      session_id: String(sessionId),
    };
    if (audioBase64 !== null) {
      body.audio_base64 = stripDataUriPrefix(audioBase64);
    } else {
      body.audio_or_text = String(audioOrText ?? "");
    }
    return requestJson("/api/session/ingest", {
      method: "POST",
      headers: {
        "X-Nurse-Id": String(nurseId),
      },
      body,
    });
  },

  saveSession({ sessionId, nurseId, approvedDartNote, nurseEdits = null }) {
    const body = {
      session_id: String(sessionId),
      approved_dart_note: approvedDartNote,
    };
    if (nurseEdits !== null) {
      body.nurse_edits = nurseEdits;
    }
    return requestJson("/api/session/save", {
      method: "POST",
      headers: {
        "X-Nurse-Id": String(nurseId),
      },
      body,
    });
  },

  endSession({ sessionId, nurseId }) {
    return requestJson("/api/session/end", {
      method: "POST",
      headers: {
        "X-Nurse-Id": String(nurseId),
      },
      body: {
        session_id: String(sessionId),
      },
    });
  },

  queryPatientHistory({ patientId, query, topK = 4 }) {
    return requestJson("/api/query_patient_history", {
      method: "POST",
      body: {
        patient_id: String(patientId),
        query: String(query).trim(),
        top_k: Number(topK),
      },
    });
  },

  fhirRead({ resourceType, patientId, nurseId }) {
    const allowed = new Set(["Observation", "MedicationRequest", "DiagnosticReport"]);
    if (!allowed.has(resourceType)) {
      throw new Error(`Unsupported FHIR resource: ${resourceType}`);
    }
    return requestJson(
      `/fhir/${resourceType}?patient=${encodeURIComponent(String(patientId))}`,
      {
        method: "GET",
        headers: {
          "X-Actor-ID": String(nurseId),
        },
      }
    );
  },

  getAuditLedger() {
    return requestJson("/api/audit/ledger");
  },

  verifyAuditTx({ txId }) {
    return requestJson("/api/audit/verify", {
      method: "POST",
      body: { tx_id: String(txId) },
    });
  },

  simulateTamper({ txId }) {
    return requestJson("/api/audit/simulate-tamper", {
      method: "POST",
      body: { tx_id: String(txId) },
    });
  },
};
