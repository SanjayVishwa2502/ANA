/**
 * Ambient Nursing Ally (ANA) — Clinical Cockpit State Machine & UI Controller
 * Enforces strict UNANCHORED -> ANCHORED -> SAVED -> UNANCHORED (End) lifecycle.
 */

import { anaApi, ApiError } from "./api.js";
import { ClinicalAudioRecorder, ClinicalCameraCapture, blobToBase64 } from "./media.js";
import {
  NASA_SUBSCALES,
  SUS_QUESTIONS,
  buildGaugeSvg,
  computeNasaTlx,
  computeSusScore,
  exportEvaluationCsv,
  exportEvaluationJson,
  loadEvaluationState,
  saveEvaluationState,
} from "./evaluation.js";

const VITAL_SCHEMA = [
  { key: "heart_rate_bpm", label: "HR", unit: "bpm", min: 0, max: 300, step: "1" },
  { key: "bp_systolic_mmhg", label: "BP Sys", unit: "mmHg", min: 0, max: 300, step: "1" },
  { key: "bp_diastolic_mmhg", label: "BP Dia", unit: "mmHg", min: 0, max: 200, step: "1" },
  { key: "spo2_percent", label: "SpO2", unit: "%", min: 0, max: 100, step: "1" },
  { key: "respiratory_rate_bpm", label: "RR", unit: "/min", min: 0, max: 100, step: "1" },
  { key: "temperature_celsius", label: "Temp", unit: "°C", min: 0, max: 50, step: "0.1" },
];

const DART_SECTIONS = ["data", "action", "response", "teaching"];

function generateClientSessionId() {
  if (window.crypto && typeof window.crypto.randomUUID === "function") {
    return window.crypto.randomUUID();
  }
  const bytes = new Uint8Array(16);
  window.crypto.getRandomValues(bytes);
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

function emptyDartPayload() {
  return {
    data: [],
    action: [],
    response: [],
    teaching: [],
    flowsheet_vitals: {},
    overall_confidence: 0.9,
    overall_badge: "GREEN",
    uncertain_fields: [],
    requires_manual_flag: false,
  };
}

function cloneDartPayload(raw) {
  if (!raw || typeof raw !== "object" || Object.keys(raw).length === 0) {
    return emptyDartPayload();
  }
  const copy = emptyDartPayload();
  for (const sec of DART_SECTIONS) {
    const arr = Array.isArray(raw[sec]) ? raw[sec] : [];
    copy[sec] = arr.map((item) => {
      const conf = clampConfidence(item?.confidence ?? 0.9);
      return {
        text: String(item?.text ?? ""),
        confidence: conf,
        status: conf >= 0.85 ? "GREEN" : "RED",
      };
    });
  }
  const vitals = raw.flowsheet_vitals && typeof raw.flowsheet_vitals === "object" ? raw.flowsheet_vitals : {};
  for (const spec of VITAL_SCHEMA) {
    const v = vitals[spec.key];
    if (v && typeof v === "object" && v.value !== undefined && v.value !== null && v.value !== "") {
      const conf = clampConfidence(v.confidence ?? 0.9);
      copy.flowsheet_vitals[spec.key] = {
        value: Number(v.value),
        confidence: conf,
        status: conf >= 0.85 ? "GREEN" : "RED",
      };
    }
  }
  return recomputeDartMetadata(copy, Boolean(raw.requires_manual_flag));
}

function clampConfidence(val) {
  const n = Number(val);
  if (!Number.isFinite(n)) return 0.9;
  return Math.max(0, Math.min(1, Math.round(n * 1000) / 1000));
}

function recomputeDartMetadata(draft, preserveManualFlag = false) {
  const confidences = [];
  const uncertain = [];

  for (const sec of DART_SECTIONS) {
    draft[sec].forEach((item, idx) => {
      item.confidence = clampConfidence(item.confidence);
      item.status = item.confidence >= 0.85 ? "GREEN" : "RED";
      confidences.push(item.confidence);
      if (item.status === "RED") {
        uncertain.push(`${sec}[${idx}]`);
      }
    });
  }

  for (const spec of VITAL_SCHEMA) {
    const v = draft.flowsheet_vitals[spec.key];
    if (v && v.value !== null && v.value !== undefined && v.value !== "") {
      v.confidence = clampConfidence(v.confidence);
      v.status = v.confidence >= 0.85 ? "GREEN" : "RED";
      confidences.push(v.confidence);
      if (v.status === "RED") {
        uncertain.push(spec.key);
      }
    } else {
      delete draft.flowsheet_vitals[spec.key];
    }
  }

  const overall = confidences.length > 0
    ? Math.round((confidences.reduce((a, b) => a + b, 0) / confidences.length) * 1000) / 1000
    : 0.9;

  draft.overall_confidence = overall;
  draft.overall_badge = overall >= 0.85 ? "GREEN" : "RED";
  draft.uncertain_fields = uncertain;
  draft.requires_manual_flag = preserveManualFlag || uncertain.length > 0 || overall < 0.85;
  return draft;
}

const appState = {
  sessionId: generateClientSessionId(),
  nurseId: "Nurse_Auth_8841",
  encounterType: "INPATIENT",
  sessionState: "UNANCHORED", // UNANCHORED | ANCHORED | SAVED
  patientId: null,
  patientName: null,
  encounterId: null,
  stagedDart: null, // null until staged or vision vitals merged
  stagedVisionVitals: {},
  visionJobs: [], // { job_id, capture_type, status, message, patient_id, staged_vision_vitals }
  visionPollTimers: new Map(),
  lastSaveReceipt: null,
  activeAuditTxId: null,
  activeAuditHash: null,
  activeAuditBlock: null,
  activeNav: "dashboard",
  panelATab: "scribe",
  panelBTab: "rag",
  evalState: loadEvaluationState(),
};

const el = (id) => document.getElementById(id);

function showToast(message, type = "info") {
  const region = el("toastRegion");
  if (!region) return;
  const node = document.createElement("div");
  node.className = `toast ${type}`;
  node.textContent = message;
  region.appendChild(node);
  setTimeout(() => node.remove(), 4200);
}

function escapeHtml(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

/* ==================== MEDIA CONTROLLERS ==================== */

let gateRecorder = null;
let scribeRecorder = null;
let gateCamera = null;
let cockpitCamera = null;
let pendingScribeAudioBase64 = null;
let pendingScribeAudioPromise = null;

function initMedia() {
  gateRecorder = new ClinicalAudioRecorder({
    canvas: el("gateWaveformCanvas"),
    onTick: (t) => {
      if (el("gateRecordTimer")) el("gateRecordTimer").textContent = t;
    },
    onStateChange: (recording) => {
      el("gateRecordBtn")?.classList.toggle("hidden", recording);
      el("gateStopBtn")?.classList.toggle("hidden", !recording);
    },
  });

  scribeRecorder = new ClinicalAudioRecorder({
    canvas: el("scribeWaveformCanvas"),
    onTick: (t) => {
      if (el("scribeRecordTimer")) el("scribeRecordTimer").textContent = t;
    },
    onStateChange: (recording) => {
      el("scribeRecordBtn")?.classList.toggle("hidden", recording);
      el("scribeStopBtn")?.classList.toggle("hidden", !recording);
      const statusText = el("scribeStatusText");
      if (statusText) {
        statusText.textContent = recording
          ? "Recording live speech (16 kHz PCM WAV)..."
          : "Silero-VAD + Whisper ASR (16 kHz PCM)";
      }
    },
  });

  gateCamera = new ClinicalCameraCapture(el("gateCameraVideo"));
  cockpitCamera = new ClinicalCameraCapture(el("cockpitCameraVideo"));
}

/* ==================== STATE SYNCHRONIZATION & RENDERING ==================== */

function isUnlocked() {
  return appState.sessionState === "ANCHORED" || appState.sessionState === "SAVED";
}

function applySessionSnapshot(snapshot, { stagedDartOverride = null } = {}) {
  if (!snapshot) return;
  appState.sessionState = snapshot.state || "UNANCHORED";
  appState.patientId = snapshot.patient_id || null;
  appState.patientName = snapshot.patient_name || null;
  appState.encounterId = snapshot.encounter_id || null;
  appState.stagedVisionVitals = snapshot.staged_vision_vitals || {};

  if (stagedDartOverride && Object.keys(stagedDartOverride).length > 0) {
    appState.stagedDart = cloneDartPayload(stagedDartOverride);
  } else if (snapshot.staged_dart && Object.keys(snapshot.staged_dart).length > 0) {
    appState.stagedDart = cloneDartPayload(snapshot.staged_dart);
  } else if (Object.keys(appState.stagedVisionVitals).length > 0 && !appState.stagedDart) {
    appState.stagedDart = cloneDartPayload({ flowsheet_vitals: appState.stagedVisionVitals });
  }

  renderAll();
}

function renderAll() {
  renderChromeAndBanner();
  renderNavigationView();
  renderDartEditor();
  renderVitalsGrid();
  renderVisionJobs();
  renderPdsaFooter();
}

function renderChromeAndBanner() {
  const unlocked = isUnlocked();

  el("sidebarNurseDisplay").textContent = appState.nurseId;
  el("bannerNursePill").textContent = appState.nurseId;
  el("sidebarSessionShort").textContent = `${appState.sessionId.slice(0, 8)}…`;

  if (unlocked && appState.patientId) {
    const displayName = appState.patientName ? `${appState.patientName} (${appState.patientId})` : appState.patientId;
    const bannerName = appState.patientName ? `${appState.patientName} — ${appState.patientId}` : appState.patientId;
    el("sidebarAnchorModeLabel").textContent = "Active Container";
    el("sidebarPatientLabel").textContent = displayName;
    el("sidebarEncounterLabel").textContent = `${appState.encounterId || "--"} (ACTIVE)`;

    el("bannerPatientPill").textContent = bannerName;
    el("bannerPatientPill").className = "pill pill-blue";
    el("bannerEncounterPill").textContent = appState.encounterId || "--";
    el("bannerEncounterPill").className = "pill pill-blue";
    el("ragPatientScopeBadge").textContent = `Locked strictly to ${appState.patientId}`;
  } else {
    el("sidebarAnchorModeLabel").textContent = "Locked Container";
    el("sidebarPatientLabel").textContent = "No Active Patient";
    el("sidebarEncounterLabel").textContent = "--";

    el("bannerPatientPill").textContent = "Unanchored — Locked";
    el("bannerPatientPill").className = "pill pill-slate";
    el("bannerEncounterPill").textContent = "--";
    el("bannerEncounterPill").className = "pill pill-slate";
    el("ragPatientScopeBadge").textContent = "Locked";
  }

  const stateBadge = el("headerSessionBadge");
  const commitPill = el("bannerCommitStatePill");
  if (appState.sessionState === "SAVED") {
    stateBadge.textContent = "STATE: SAVED";
    stateBadge.className = "pill pill-green";
    commitPill.textContent = "COMMITTED_TO_5_TIERS";
    commitPill.className = "pill pill-green";
  } else if (appState.sessionState === "ANCHORED") {
    stateBadge.textContent = "STATE: ANCHORED";
    stateBadge.className = "pill pill-green";
    if (appState.stagedDart) {
      commitPill.textContent = "PENDING_HITL_APPROVAL";
      commitPill.className = "pill pill-amber";
    } else {
      commitPill.textContent = "ANCHORED_READY_TO_CHART";
      commitPill.className = "pill pill-blue";
    }
  } else {
    stateBadge.textContent = "STATE: UNANCHORED";
    stateBadge.className = "pill pill-slate";
    commitPill.textContent = "LOCKED_AWAITING_ANCHOR";
    commitPill.className = "pill pill-amber";
  }

  // Strictly lock Save/End controls when unanchored
  el("headerSaveBtn").disabled = !unlocked;
  el("headerEndBtn").disabled = !unlocked;
  el("approveSaveBtn").disabled = !unlocked;
  el("endSessionBtn").disabled = !unlocked;
  el("stageIngestBtn").disabled = !unlocked;
  el("ragQueryBtn").disabled = !unlocked;
  el("refreshFhirBtn").disabled = !unlocked;

  // Sidebar lock indicators
  for (const [btnId, lockId] of [
    ["navScribeBtn", "navScribeLock"],
    ["navRagBtn", "navRagLock"],
    ["navFhirBtn", "navFhirLock"],
  ]) {
    el(btnId)?.classList.toggle("is-locked", !unlocked);
    el(lockId)?.classList.toggle("hidden", unlocked);
  }
}

function renderNavigationView() {
  const unlocked = isUnlocked();
  const nav = appState.activeNav;

  document.querySelectorAll("[data-nav]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.nav === nav);
  });

  const gate = el("onboardingGate");
  const cockpit = el("clinicalCockpit");
  const auditView = el("standaloneAuditView");
  const pdsaView = el("pdsaEvaluationView");
  const panelA = el("panelACard");
  const panelB = el("panelBCard");
  const panelC = el("panelCCard");
  const grid = el("dashboardGrid");

  gate.classList.add("hidden");
  cockpit.classList.add("hidden");
  auditView.classList.add("hidden");
  pdsaView.classList.add("hidden");

  if (nav === "pdsa") {
    pdsaView.classList.remove("hidden");
    renderEvaluationView();
    return;
  }

  if (nav === "audit") {
    // Move Panel C cleanly or show standalone audit view when unanchored/audit-focused
    if (unlocked) {
      cockpit.classList.remove("hidden");
      panelA.classList.add("hidden");
      panelB.classList.add("hidden");
      panelC.classList.remove("hidden");
      grid.style.gridTemplateColumns = "1fr";
    } else {
      auditView.classList.remove("hidden");
      el("standaloneAuditMount").appendChild(panelC);
      panelC.classList.remove("hidden");
    }
    refreshAuditLedger();
    return;
  }

  // Ensure Panel C is back in cockpit right stack when not in unanchored standalone audit view
  const rightStack = document.querySelector(".cockpit-right-stack");
  if (rightStack && panelC.parentElement !== rightStack) {
    rightStack.appendChild(panelC);
  }

  if (!unlocked) {
    gate.classList.remove("hidden");
    return;
  }

  cockpit.classList.remove("hidden");
  panelA.classList.remove("hidden");
  panelB.classList.remove("hidden");
  panelC.classList.remove("hidden");
  grid.style.gridTemplateColumns = "";

  if (nav === "scribe") {
    panelB.classList.add("hidden");
    panelC.classList.add("hidden");
    grid.style.gridTemplateColumns = "1fr";
  } else if (nav === "rag") {
    panelA.classList.add("hidden");
    panelC.classList.add("hidden");
    grid.style.gridTemplateColumns = "1fr";
    setPanelBTab("rag");
  } else if (nav === "fhir") {
    panelA.classList.add("hidden");
    panelC.classList.add("hidden");
    grid.style.gridTemplateColumns = "1fr";
    setPanelBTab("fhir");
  }
}

function setPanelATab(tab) {
  appState.panelATab = tab;
  document.querySelectorAll("[data-panel-a-tab]").forEach((b) => {
    b.classList.toggle("active", b.dataset.panelATab === tab);
  });
  el("panelAScribeTab").classList.toggle("hidden", tab !== "scribe");
  el("panelAVisionTab").classList.toggle("hidden", tab !== "vision");
}

function setPanelBTab(tab) {
  appState.panelBTab = tab;
  document.querySelectorAll("[data-panel-b-tab]").forEach((b) => {
    b.classList.toggle("active", b.dataset.panelBTab === tab);
  });
  el("historicalQueryPanel").classList.toggle("hidden", tab !== "rag");
  el("fhirSnapshotPanel").classList.toggle("hidden", tab !== "fhir");
  if (tab === "fhir" && isUnlocked() && appState.patientId) {
    loadFhirSnapshot();
  }
}

/* ==================== DART & VITALS HITL EDITOR ==================== */

function ensureStagedDart() {
  if (!appState.stagedDart) {
    appState.stagedDart = emptyDartPayload();
  }
  return appState.stagedDart;
}

function renderDartEditor() {
  const draft = appState.stagedDart;
  const overallBadge = el("dartOverallBadge");
  const manualFlagPill = el("dartManualFlagPill");
  const uncertainBanner = el("dartUncertainBanner");

  if (!draft) {
    overallBadge.textContent = "Overall: No Draft Staged";
    overallBadge.className = "pill pill-slate";
    manualFlagPill.classList.add("hidden");
    uncertainBanner.classList.add("hidden");
  } else {
    recomputeDartMetadata(draft, draft.requires_manual_flag);
    overallBadge.textContent = `Overall: ${Math.round(draft.overall_confidence * 100)}% ${draft.overall_badge}`;
    overallBadge.className = `pill ${draft.overall_badge === "GREEN" ? "pill-green" : "pill-red"}`;
    manualFlagPill.classList.toggle("hidden", !draft.requires_manual_flag);
    if (draft.uncertain_fields.length > 0) {
      uncertainBanner.classList.remove("hidden");
      uncertainBanner.textContent = `Low-confidence fields (< 0.85) requiring nurse review: ${draft.uncertain_fields.join(", ")}`;
    } else {
      uncertainBanner.classList.add("hidden");
    }
  }

  for (const sec of DART_SECTIONS) {
    const card = document.querySelector(`[data-dart-section="${sec}"]`);
    const badge = document.querySelector(`[data-section-badge="${sec}"]`);
    const itemsBox = document.querySelector(`[data-section-items="${sec}"]`);
    const items = draft ? draft[sec] : [];

    itemsBox.innerHTML = "";
    card.classList.remove("status-green", "status-red");

    if (items.length === 0) {
      badge.textContent = "Empty";
      badge.className = "pill pill-slate";
      const emptyNote = document.createElement("div");
      emptyNote.style.cssText = "font-size: 11.5px; color: var(--text-muted); padding: 4px 2px;";
      emptyNote.textContent = "No items staged yet.";
      itemsBox.appendChild(emptyNote);
      continue;
    }

    const hasRed = items.some((i) => i.status === "RED");
    card.classList.add(hasRed ? "status-red" : "status-green");
    badge.textContent = hasRed ? "RED · Review" : "GREEN · High Conf";
    badge.className = `pill ${hasRed ? "pill-red" : "pill-green"}`;

    items.forEach((item, idx) => {
      const row = document.createElement("div");
      row.className = "dart-item-row";

      const top = document.createElement("div");
      top.className = "dart-item-top";

      const confBadge = document.createElement("span");
      confBadge.className = `pill ${item.status === "GREEN" ? "pill-green" : "pill-red"}`;
      confBadge.textContent = `${item.confidence.toFixed(2)} ${item.status}`;

      const btnGroup = document.createElement("div");
      btnGroup.style.display = "flex";
      btnGroup.style.gap = "4px";

      if (item.status === "RED") {
        const verifyBtn = document.createElement("button");
        verifyBtn.type = "button";
        verifyBtn.className = "btn btn-subtle btn-sm";
        verifyBtn.textContent = "Verify ✓";
        verifyBtn.title = "Mark reviewed & verified by nurse (0.95 GREEN)";
        verifyBtn.addEventListener("click", () => {
          item.confidence = 0.95;
          item.status = "GREEN";
          draft.requires_manual_flag = false;
          renderDartEditor();
          renderChromeAndBanner();
        });
        btnGroup.appendChild(verifyBtn);
      }

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn btn-subtle btn-sm";
      delBtn.textContent = "✕";
      delBtn.title = "Remove item";
      delBtn.addEventListener("click", () => {
        draft[sec].splice(idx, 1);
        renderDartEditor();
        renderChromeAndBanner();
      });
      btnGroup.appendChild(delBtn);

      top.appendChild(confBadge);
      top.appendChild(btnGroup);

      const ta = document.createElement("textarea");
      ta.className = "dart-item-textarea";
      ta.value = item.text;
      ta.addEventListener("input", () => {
        item.text = ta.value;
      });

      row.appendChild(top);
      row.appendChild(ta);
      itemsBox.appendChild(row);
    });
  }
}

function renderVitalsGrid() {
  const container = el("dartVitalsList");
  if (!container) return;
  container.innerHTML = "";

  const flowsheet = appState.stagedDart?.flowsheet_vitals || {};

  for (const spec of VITAL_SCHEMA) {
    const entry = flowsheet[spec.key] || null;
    const chip = document.createElement("div");
    chip.className = "vital-chip";
    if (entry) {
      chip.classList.add(entry.status === "GREEN" ? "status-green" : "status-red");
    }

    const head = document.createElement("div");
    head.className = "vital-chip-head";

    const labelSpan = document.createElement("span");
    labelSpan.textContent = spec.label;

    const badge = document.createElement("span");
    if (entry) {
      badge.className = `pill ${entry.status === "GREEN" ? "pill-green" : "pill-red"}`;
      badge.style.padding = "1px 6px";
      badge.style.fontSize = "10.5px";
      badge.textContent = `${entry.confidence.toFixed(2)} ${entry.status}`;
    } else {
      badge.className = "pill pill-slate";
      badge.style.padding = "1px 6px";
      badge.style.fontSize = "10.5px";
      badge.textContent = "--";
    }
    head.appendChild(labelSpan);
    head.appendChild(badge);

    const inputRow = document.createElement("div");
    inputRow.className = "vital-input-row";

    const input = document.createElement("input");
    input.type = "number";
    input.className = "vital-input";
    input.min = String(spec.min);
    input.max = String(spec.max);
    input.step = spec.step;
    input.placeholder = "--";
    input.dataset.vitalKey = spec.key;
    input.value = entry && entry.value !== null && entry.value !== undefined ? String(entry.value) : "";

    input.addEventListener("change", () => {
      const draft = ensureStagedDart();
      const rawVal = input.value.trim();
      if (rawVal === "") {
        delete draft.flowsheet_vitals[spec.key];
      } else {
        const num = Number(rawVal);
        if (!Number.isFinite(num) || num < spec.min || num > spec.max) {
          showToast(`${spec.label} must be between ${spec.min} and ${spec.max} ${spec.unit}.`, "error");
          input.value = entry?.value ?? "";
          return;
        }
        // Nurse manually entered/edited vital => verified 0.95 GREEN
        draft.flowsheet_vitals[spec.key] = {
          value: num,
          confidence: 0.95,
          status: "GREEN",
        };
      }
      renderDartEditor();
      renderVitalsGrid();
      renderChromeAndBanner();
    });

    const unit = document.createElement("span");
    unit.className = "vital-unit";
    unit.textContent = spec.unit;

    inputRow.appendChild(input);
    inputRow.appendChild(unit);

    chip.appendChild(head);
    chip.appendChild(inputRow);
    container.appendChild(chip);
  }
}

/* ==================== STAGE 1: ANCHORING HANDLERS ==================== */

function showGateAlert(message, tone = "amber") {
  const box = el("gateAlertBox");
  if (!box) return;
  box.className = `alert-box alert-${tone}`;
  box.textContent = message;
  box.classList.remove("hidden");
}

function clearGateAlert() {
  el("gateAlertBox")?.classList.add("hidden");
}

async function handleManualAnchor() {
  clearGateAlert();
  const mrn = el("manualMrnInput").value.trim();
  if (!mrn) {
    showGateAlert("Please enter a patient MRN before anchoring.", "amber");
    return;
  }

  const btn = el("manualAnchorBtn");
  btn.disabled = true;
  try {
    const res = await anaApi.anchorManual({
      sessionId: appState.sessionId,
      nurseId: appState.nurseId,
      mrn,
      encounterType: appState.encounterType,
    });
    applySessionSnapshot(res.session, { stagedDartOverride: res.staged_dart });
    showToast(res.message || "Patient anchored.", "success");
    refreshAuditLedger();
  } catch (err) {
    handleAnchorError(err);
  } finally {
    btn.disabled = false;
  }
}

async function handleVerbalAnchor({ audioBase64 = null } = {}) {
  clearGateAlert();
  const transcript = el("verbalAnchorInput").value.trim();
  if (audioBase64 === null && !transcript) {
    showGateAlert("Speak into the microphone or enter a verbal declaration first.", "amber");
    return;
  }

  const btn = el("verbalAnchorBtn");
  btn.disabled = true;
  try {
    const res = await anaApi.anchorVerbal({
      sessionId: appState.sessionId,
      nurseId: appState.nurseId,
      audioOrTranscript: audioBase64 === null ? transcript : null,
      audioBase64,
    });

    if (res.status === "UNANCHORED_PROMPT") {
      applySessionSnapshot(res.session);
      showGateAlert(res.message, "amber");
      return;
    }

    applySessionSnapshot(res.session, { stagedDartOverride: res.staged_dart });
    showToast(res.message || "Verbal anchor verified.", "success");
    refreshAuditLedger();
  } catch (err) {
    handleAnchorError(err);
  } finally {
    btn.disabled = false;
  }
}

function handleAnchorError(err) {
  if (err instanceof ApiError) {
    if (err.status === 403 || err.code === "RBAC_DENIED") {
      showGateAlert(`RBAC Access Denied (403): ${err.detail}`, "red");
    } else if (err.status === 404 || err.code === "NOT_FOUND") {
      showGateAlert(`Patient Not Found (404): ${err.detail}`, "red");
    } else {
      showGateAlert(`Validation Error (${err.status}): ${err.detail}`, "red");
    }
    showToast(err.detail, "error");
  } else {
    showGateAlert(err.message || "Anchoring failed.", "red");
    showToast(err.message || "Anchoring failed.", "error");
  }
}

/* ==================== DECOUPLED ASYNC VISION QUEUE ==================== */

async function queueVisionImage(imageBase64, captureType) {
  try {
    const res = await anaApi.queueVision({
      sessionId: appState.sessionId,
      nurseId: appState.nurseId,
      imageBase64,
      captureType,
    });

    const jobEntry = {
      job_id: res.job_id,
      capture_type: captureType,
      status: res.status || "QUEUED",
      message: res.message || null,
      patient_id: res.patient_id || null,
      staged_vision_vitals: res.staged_vision_vitals || {},
    };
    appState.visionJobs.unshift(jobEntry);
    renderVisionJobs();
    startVisionPolling(res.job_id, captureType);
    showToast(`Vision job ${res.job_id.slice(0, 8)} queued (${captureType}).`, "info");
  } catch (err) {
    showToast(err.detail || err.message || "Unable to queue vision capture.", "error");
    if (!isUnlocked()) {
      showGateAlert(err.detail || err.message || "Vision queue failed.", "red");
    }
  }
}

function startVisionPolling(jobId, captureType) {
  if (appState.visionPollTimers.has(jobId)) return;

  const pollOnce = async () => {
    try {
      const job = await anaApi.pollVisionJob({ jobId, nurseId: appState.nurseId });
      const idx = appState.visionJobs.findIndex((j) => j.job_id === jobId);
      if (idx !== -1) {
        appState.visionJobs[idx] = { ...appState.visionJobs[idx], ...job };
      }

      if (job.status === "COMPLETED" || job.status === "FAILED") {
        stopVisionPolling(jobId);
        renderVisionJobs();

        if (job.status === "FAILED") {
          showToast(`Vision job failed: ${job.message || "Unknown error"}`, "error");
          if (!isUnlocked()) {
            showGateAlert(`Vision job failed: ${job.message || "Unable to read image."}`, "red");
          }
          return;
        }

        // Sync session state from backend (checks wristband auto-anchor & merged vision vitals)
        const snapshot = await anaApi.getSessionState({
          sessionId: appState.sessionId,
          nurseId: appState.nurseId,
        });

        const hasNewVitals =
          job.staged_vision_vitals && Object.keys(job.staged_vision_vitals).length > 0;

        if (hasNewVitals) {
          appState.stagedVisionVitals = {
            ...appState.stagedVisionVitals,
            ...job.staged_vision_vitals,
          };
          if (!appState.stagedDart && (!snapshot.staged_dart || Object.keys(snapshot.staged_dart).length === 0)) {
            appState.stagedDart = cloneDartPayload({ flowsheet_vitals: appState.stagedVisionVitals });
          } else if (appState.stagedDart) {
            for (const [k, v] of Object.entries(job.staged_vision_vitals)) {
              appState.stagedDart.flowsheet_vitals[k] = v;
            }
            appState.stagedDart.requires_manual_flag = true;
          }
        }

        applySessionSnapshot(snapshot);

        if (captureType === "WRISTBAND" || captureType === "AUTO") {
          if (snapshot.state === "ANCHORED") {
            showToast(`Wristband anchored patient ${snapshot.patient_id}. Cockpit unlocked.`, "success");
          } else {
            showToast("Vision job completed (no wristband MRN detected).", "info");
          }
        } else if (hasNewVitals) {
          showToast("Bedside vitals extracted (0.75 RED) and merged for review.", "info");
        } else {
          showToast("Vision job completed.", "info");
        }
        return;
      }

      renderVisionJobs();
    } catch (err) {
      stopVisionPolling(jobId);
      showToast(err.detail || err.message || "Vision job polling stopped.", "error");
    }
  };

  const timer = setInterval(pollOnce, 1500);
  appState.visionPollTimers.set(jobId, timer);
  // Also trigger first quick check after 500ms without blocking UI
  setTimeout(pollOnce, 500);
}

function stopVisionPolling(jobId) {
  const timer = appState.visionPollTimers.get(jobId);
  if (timer) {
    clearInterval(timer);
    appState.visionPollTimers.delete(jobId);
  }
}

function clearAllVisionPollers() {
  for (const timer of appState.visionPollTimers.values()) {
    clearInterval(timer);
  }
  appState.visionPollTimers.clear();
}

function renderVisionJobs() {
  const activeCount = appState.visionJobs.filter(
    (j) => j.status === "QUEUED" || j.status === "PROCESSING"
  ).length;

  const bannerPill = el("bannerVisionPill");
  const workerText = el("visionWorkerText");
  const visionDot = el("visionDot");

  if (activeCount > 0) {
    bannerPill.textContent = `${activeCount} Processing`;
    bannerPill.className = "pill pill-amber";
    workerText.textContent = `PROCESSING (${activeCount})`;
    visionDot.className = "status-dot online";
  } else if (appState.visionJobs.length > 0) {
    bannerPill.textContent = `${appState.visionJobs.length} Completed`;
    bannerPill.className = "pill pill-green";
    workerText.textContent = "IDLE";
    visionDot.className = "status-dot idle";
  } else {
    bannerPill.textContent = "Idle";
    bannerPill.className = "pill pill-slate";
    workerText.textContent = "IDLE";
    visionDot.className = "status-dot idle";
  }

  for (const targetId of ["gateVisionJobsList", "cockpitVisionJobsList"]) {
    const container = el(targetId);
    if (!container) continue;
    container.innerHTML = "";
    for (const job of appState.visionJobs.slice(0, 5)) {
      const row = document.createElement("div");
      row.className = "vision-job-pill";

      const badgeClass =
        job.status === "COMPLETED"
          ? "pill-green"
          : job.status === "FAILED"
            ? "pill-red"
            : "pill-amber";

      const vitalsCount = Object.keys(job.staged_vision_vitals || {}).length;
      const summary = job.patient_id
        ? `MRN: ${job.patient_id}${vitalsCount ? ` · ${vitalsCount} vitals` : ""}`
        : vitalsCount
          ? `${vitalsCount} vitals staged`
          : job.message || job.capture_type;

      row.innerHTML = `
        <span><strong class="mono">${escapeHtml(job.job_id.slice(0, 8))}</strong> · ${escapeHtml(job.capture_type)} · ${escapeHtml(summary)}</span>
        <span class="pill ${badgeClass}">${escapeHtml(job.status)}</span>
      `;
      container.appendChild(row);
    }
  }
}

/* ==================== STAGE 2: INGEST, RAG, FHIR, SAVE ==================== */

async function handleIngestObservation({ audioBase64 = null } = {}) {
  if (!isUnlocked()) {
    showToast("Session is unanchored. Anchor a patient MRN first.", "error");
    return;
  }
  const btn = el("stageIngestBtn");
  btn.disabled = true;
  try {
    let stagedAudioBase64 = audioBase64;
    if (stagedAudioBase64 === null && scribeRecorder?.isRecording) {
      const recording = await scribeRecorder.stop();
      stagedAudioBase64 = recording?.base64 ?? null;
    }

    if (stagedAudioBase64 === null) {
      stagedAudioBase64 = pendingScribeAudioPromise
        ? await pendingScribeAudioPromise
        : null;
    }
    if (stagedAudioBase64 === null) {
      stagedAudioBase64 = pendingScribeAudioBase64;
    }
    const text = el("scribeTextInput").value.trim();
    if (stagedAudioBase64 === null && !text) {
      showToast("Dictate or enter clinical observation text first.", "error");
      return;
    }

    el("scribeStatusBadge").textContent = "Staging via Tier 1 & 2...";
    const res = await anaApi.ingestObservation({
      sessionId: appState.sessionId,
      nurseId: appState.nurseId,
      audioOrText: stagedAudioBase64 === null ? text : null,
      audioBase64: stagedAudioBase64,
    });
    appState.stagedDart = cloneDartPayload(res.staged_dart);
    el("scribeTranscriptOutput").value = res.transcript || text;
    if (stagedAudioBase64 !== null && !text) {
      el("scribeTextInput").value = res.transcript || "";
    }
    if (stagedAudioBase64 !== null) {
      pendingScribeAudioBase64 = null;
      pendingScribeAudioPromise = null;
    }
    el("scribeStatusBadge").textContent = "Staged (Pre-Save HITL Review)";
    renderAll();
    showToast("Observation staged for HITL review (no EHR/RAG write yet).", "success");
  } catch (err) {
    el("scribeStatusBadge").textContent = "Ingest Error";
    showToast(err.detail || err.message || "Ingest failed.", "error");
  } finally {
    btn.disabled = !isUnlocked();
  }
}

async function handleRagQuery() {
  if (!isUnlocked() || !appState.patientId) {
    showToast("Anchor a patient session before querying history.", "error");
    return;
  }
  const query = el("ragQueryInput").value.trim();
  if (!query) {
    showToast("Enter a clinical question.", "error");
    return;
  }

  const btn = el("ragQueryBtn");
  btn.disabled = true;
  try {
    const res = await anaApi.queryPatientHistory({
      patientId: appState.patientId,
      query,
      topK: 4,
    });
    el("ragResultBox").classList.remove("hidden");
    const latency = res.latency_ms ?? res.retrieval_latency_ms ?? 0;
    el("ragLatencyText").textContent = `${Number(latency).toFixed(1)} ms`;
    el("ragAnswerText").textContent = res.answer || "No relevant history found.";

    const sourcesEl = el("ragSourcesList");
    sourcesEl.innerHTML = "";
    const sources = Array.isArray(res.sources) ? res.sources : [];
    if (sources.length === 0) {
      sourcesEl.innerHTML = `<div style="font-size: 12px; color: var(--text-muted);">No matching chunks indexed for ${escapeHtml(appState.patientId)}.</div>`;
    } else {
      for (const src of sources) {
        const item = document.createElement("div");
        item.className = "rag-source-item";
        const ageHrs = src.age_hours !== undefined ? `${Number(src.age_hours).toFixed(1)}h ago` : "--";
        const decay = src.decay_weight !== undefined ? Number(src.decay_weight).toFixed(2) : "--";
        const finalScore = src.final_score !== undefined ? Number(src.final_score).toFixed(3) : "--";
        item.innerHTML = `
          <div style="display: flex; justify-content: space-between; gap: 8px; font-weight: 700; margin-bottom: 3px;">
            <span>${escapeHtml(src.section || "NOTE")} (${escapeHtml(ageHrs)})</span>
            <span class="mono" style="color: var(--brand-teal);">Decay ${escapeHtml(decay)} · Score ${escapeHtml(finalScore)}</span>
          </div>
          <div style="color: var(--text-secondary);">${escapeHtml(src.content || "")}</div>
        `;
        sourcesEl.appendChild(item);
      }
    }
  } catch (err) {
    showToast(err.detail || err.message || "RAG query failed.", "error");
  } finally {
    btn.disabled = !isUnlocked();
  }
}

async function loadFhirSnapshot() {
  if (!isUnlocked() || !appState.patientId) return;
  const alertBox = el("fhirAlertBox");
  const countsEl = el("fhirSummaryCounts");
  const listEl = el("fhirResourcesList");
  alertBox.classList.add("hidden");
  listEl.innerHTML = `<div style="font-size: 12px; color: var(--text-muted);">Loading Smart-on-FHIR bundles...</div>`;

  try {
    const [obsBundle, medBundle, repBundle] = await Promise.all([
      anaApi.fhirRead({ resourceType: "Observation", patientId: appState.patientId, nurseId: appState.nurseId }),
      anaApi.fhirRead({ resourceType: "MedicationRequest", patientId: appState.patientId, nurseId: appState.nurseId }),
      anaApi.fhirRead({ resourceType: "DiagnosticReport", patientId: appState.patientId, nurseId: appState.nurseId }),
    ]);

    const obs = (obsBundle?.entry || []).map((e) => e.resource).filter(Boolean);
    const meds = (medBundle?.entry || []).map((e) => e.resource).filter(Boolean);
    const reps = (repBundle?.entry || []).map((e) => e.resource).filter(Boolean);

    countsEl.innerHTML = `
      <span class="pill pill-blue">Observations: ${obs.length}</span>
      <span class="pill pill-green">MedicationRequests: ${meds.length}</span>
      <span class="pill pill-amber">DiagnosticReports: ${reps.length}</span>
    `;

    listEl.innerHTML = "";
    const renderGroup = (title, items, formatter) => {
      if (items.length === 0) return;
      const heading = document.createElement("div");
      heading.style.cssText = "font-size: 11.5px; font-weight: 800; color: var(--text-muted); text-transform: uppercase; margin-top: 4px;";
      heading.textContent = title;
      listEl.appendChild(heading);

      for (const item of items) {
        const card = document.createElement("div");
        card.className = "fhir-item";
        card.innerHTML = formatter(item);
        listEl.appendChild(card);
      }
    };

    renderGroup("Observations", obs, (o) => {
      const label = o.code?.text || o.code?.coding?.[0]?.display || "Observation";
      const val = o.valueString || (o.valueQuantity ? `${o.valueQuantity.value} ${o.valueQuantity.unit || ""}` : "--");
      const dt = o.effectiveDateTime ? new Date(o.effectiveDateTime).toLocaleString() : "";
      return `<strong>${escapeHtml(label)}</strong>: <span class="mono">${escapeHtml(val)}</span> <span style="float:right; font-size:11px; color:var(--text-muted);">${escapeHtml(dt)}</span>`;
    });

    renderGroup("Medication Requests", meds, (m) => {
      const med = m.medicationCodeableConcept?.text || "Medication";
      const status = m.status || "active";
      return `<strong>${escapeHtml(med)}</strong> <span class="pill pill-slate" style="float:right; padding:1px 6px; font-size:10.5px;">${escapeHtml(status)}</span>`;
    });

    renderGroup("Diagnostic Reports", reps, (r) => {
      const title = r.code?.text || "Report";
      const conclusion = r.conclusion || r.status || "";
      return `<strong>${escapeHtml(title)}</strong>: ${escapeHtml(conclusion)}`;
    });

    if (obs.length + meds.length + reps.length === 0) {
      listEl.innerHTML = `<div style="font-size: 12.5px; color: var(--text-muted);">No FHIR records found for ${escapeHtml(appState.patientId)}.</div>`;
    }
  } catch (err) {
    alertBox.textContent = err.detail || err.message || "Unable to fetch FHIR records.";
    alertBox.classList.remove("hidden");
    listEl.innerHTML = "";
  }
}

/* ==================== STAGE 3: SAVE, RECEIPT, AUDIT, END ==================== */

async function handleApproveAndSave() {
  if (!isUnlocked()) return;
  const draft = recomputeDartMetadata(cloneDartPayload(appState.stagedDart || emptyDartPayload()));

  const btn1 = el("approveSaveBtn");
  const btn2 = el("headerSaveBtn");
  btn1.disabled = true;
  btn2.disabled = true;

  try {
    const receipt = await anaApi.saveSession({
      sessionId: appState.sessionId,
      nurseId: appState.nurseId,
      approvedDartNote: draft,
    });
    appState.sessionState = "SAVED";
    appState.lastSaveReceipt = receipt;
    appState.activeAuditTxId = receipt.tx_id;
    appState.activeAuditHash = receipt.sha256_hash;
    appState.activeAuditBlock = receipt.ledger_block_index;

    renderAll();
    showSaveReceiptModal(receipt);
    refreshAuditLedger();
    if (appState.panelBTab === "fhir") loadFhirSnapshot();
    showToast("Approved DART note committed across all 5 tiers.", "success");
  } catch (err) {
    showToast(err.detail || err.message || "Save failed.", "error");
  } finally {
    btn1.disabled = !isUnlocked();
    btn2.disabled = !isUnlocked();
  }
}

function showSaveReceiptModal(receipt) {
  const grid = el("receiptDetailsGrid");
  grid.innerHTML = `
    <div class="receipt-key">tx_id</div>
    <div class="mono">${escapeHtml(receipt.tx_id)}</div>
    <div class="receipt-key">sha256_hash</div>
    <div class="hash-snippet">${escapeHtml(receipt.sha256_hash)}</div>
    <div class="receipt-key">patient_id</div>
    <div class="mono">${escapeHtml(receipt.patient_id)}</div>
    <div class="receipt-key">encounter_id</div>
    <div class="mono">${escapeHtml(receipt.encounter_id)}</div>
    <div class="receipt-key">fhir_resource_ids</div>
    <div class="mono">${escapeHtml((receipt.fhir_resource_ids || []).join(", ") || "None")}</div>
    <div class="receipt-key">rag_chunks_indexed</div>
    <div class="mono">${escapeHtml(receipt.rag_chunks_indexed)}</div>
    <div class="receipt-key">ledger_block_index</div>
    <div class="mono">#${escapeHtml(receipt.ledger_block_index)}</div>
  `;
  el("saveReceiptModal").classList.remove("hidden");
}

function closeSaveReceiptModal() {
  el("saveReceiptModal").classList.add("hidden");
}

async function handleEndSession() {
  if (!isUnlocked()) return;
  closeSaveReceiptModal();

  try {
    await anaApi.endSession({
      sessionId: appState.sessionId,
      nurseId: appState.nurseId,
    });
  } catch (err) {
    showToast(err.detail || err.message || "Error closing server session; clearing local state.", "error");
  }

  // Stop any active media & vision polling immediately
  clearAllVisionPollers();
  gateCamera?.stop();
  cockpitCamera?.stop();
  if (gateRecorder?.isRecording) await gateRecorder.stop().catch(() => {});
  if (scribeRecorder?.isRecording) await scribeRecorder.stop().catch(() => {});

  // Wipe all PHI & clinical drafts from browser memory and DOM, then rotate session_id
  appState.sessionId = generateClientSessionId();
  appState.sessionState = "UNANCHORED";
  appState.patientId = null;
  appState.patientName = null;
  appState.encounterId = null;
  appState.stagedDart = null;
  appState.stagedVisionVitals = {};
  appState.visionJobs = [];
  appState.lastSaveReceipt = null;
  appState.activeAuditTxId = null;
  appState.activeAuditHash = null;
  appState.activeAuditBlock = null;
  appState.activeNav = "dashboard";

  // Clear DOM inputs & patient-scoped outputs
  el("verbalAnchorInput").value = "";
  el("scribeTextInput").value = "";
  el("scribeTranscriptOutput").value = "";
  pendingScribeAudioBase64 = null;
  pendingScribeAudioPromise = null;
  el("ragResultBox").classList.add("hidden");
  el("ragAnswerText").textContent = "";
  el("ragSourcesList").innerHTML = "";
  el("fhirResourcesList").innerHTML = "";
  el("fhirSummaryCounts").innerHTML = "";
  el("fhirAlertBox").classList.add("hidden");
  el("auditVerifyResultBox").classList.add("hidden");
  el("gateCameraPreview").classList.add("hidden");
  el("gateCameraPlaceholder").classList.remove("hidden");
  el("cockpitCameraPreview").classList.add("hidden");
  el("cockpitCameraPlaceholder").classList.remove("hidden");
  clearGateAlert();

  renderAll();
  showToast("Patient session ended. PHI wiped and new session locked.", "info");
}

/* ==================== TIER 5 AUDIT & TAMPER INSPECTOR ==================== */

const PAYLOAD_AUDIT_ACTIONS = new Set(["DART_NOTE_APPROVED", "HITL_DART_SAVED"]);

function isPayloadAuditRecord(record) {
  return PAYLOAD_AUDIT_ACTIONS.has(record.action_type);
}

async function refreshAuditLedger() {
  try {
    const data = await anaApi.getAuditLedger();
    const chainBadge = el("ledgerChainBadge");
    chainBadge.textContent = data.chain_intact ? "CHAIN INTACT" : "CHAIN COMPROMISED";
    chainBadge.className = `pill ${data.chain_intact ? "pill-green" : "pill-red"}`;

    const records = Array.isArray(data.records) ? [...data.records].reverse() : [];
    const listEl = el("auditLedgerRows");
    listEl.innerHTML = "";
    const payloadRecords = records.filter(isPayloadAuditRecord);

    if (!payloadRecords.some((record) => record.tx_id === appState.activeAuditTxId)) {
      const savedRec = payloadRecords[0];
      appState.activeAuditTxId = savedRec?.tx_id || null;
      appState.activeAuditHash = savedRec?.payload_sha256 || null;
      appState.activeAuditBlock = savedRec?.block_index ?? null;
    }

    el("auditTargetTxId").textContent =
      appState.activeAuditTxId || "No approved DART record";
    el("auditTargetHash").textContent = appState.activeAuditHash || "--";
    el("auditTargetBlock").textContent =
      appState.activeAuditBlock !== null && appState.activeAuditBlock !== undefined
        ? `Block #${appState.activeAuditBlock}`
        : "Block #--";

    if (records.length === 0) {
      listEl.innerHTML = `<div style="font-size: 12px; color: var(--text-muted);">No ledger blocks recorded yet.</div>`;
      return;
    }

    for (const rec of records) {
      const row = document.createElement("div");
      const payloadBacked = isPayloadAuditRecord(rec);
      row.className = "ledger-row";
      if (rec.tx_id === appState.activeAuditTxId) {
        row.classList.add("is-selected");
      }
      row.style.cursor = payloadBacked ? "pointer" : "not-allowed";
      row.style.opacity = payloadBacked ? "1" : "0.62";
      row.title = payloadBacked
        ? "Select this saved DART record for integrity checks."
        : "Hash-only audit event; no encrypted DART payload is stored.";
      const shortHash = rec.payload_sha256 ? `${rec.payload_sha256.slice(0, 14)}…` : "--";
      const token = rec.patient_id || "--";
      row.innerHTML = `
        <div style="min-width: 0;">
          <div><strong>${escapeHtml(rec.action_type || "EVENT")}</strong> · <span class="mono">#${escapeHtml(rec.block_index ?? "--")}</span></div>
          <div class="mono" style="font-size: 10.5px; color: var(--text-muted);">
            tx: ${escapeHtml((rec.tx_id || "").slice(0, 14))} · token: ${escapeHtml(token)}
          </div>
        </div>
        <div class="mono" style="text-align: right; color: var(--text-secondary);">
          ${escapeHtml(shortHash)}
        </div>
      `;
      row.addEventListener("click", () => {
        if (!payloadBacked) {
          showToast(
            "This hash-only event has no saved DART payload. Select a saved DART record.",
            "info"
          );
          return;
        }
        appState.activeAuditTxId = rec.tx_id;
        appState.activeAuditHash = rec.payload_sha256;
        appState.activeAuditBlock = rec.block_index;
        listEl.querySelectorAll(".ledger-row.is-selected").forEach((selectedRow) => {
          selectedRow.classList.remove("is-selected");
        });
        row.classList.add("is-selected");
        el("auditTargetTxId").textContent = rec.tx_id || "None";
        el("auditTargetHash").textContent = rec.payload_sha256 || "--";
        el("auditTargetBlock").textContent = `Block #${rec.block_index ?? "--"}`;
        el("auditVerifyResultBox").classList.add("hidden");
      });
      listEl.appendChild(row);
    }
  } catch (err) {
    showToast(err.detail || err.message || "Unable to read audit ledger.", "error");
  }
}

async function handleVerifyIntegrity() {
  if (!appState.activeAuditTxId) {
    showToast("Save or select an approved DART record first.", "error");
    return;
  }
  const box = el("auditVerifyResultBox");
  try {
    const res = await anaApi.verifyAuditTx({ txId: appState.activeAuditTxId });
    box.classList.remove("hidden");
    if (res.verified && !res.alert_triggered) {
      box.className = "alert-box alert-green";
      box.innerHTML = `
        <strong>✓ CRYPTOGRAPHIC INTEGRITY VERIFIED</strong><br/>
        <span class="mono" style="font-size: 11px;">Anchored: ${escapeHtml(res.anchored_sha256)}<br/>Recomputed: ${escapeHtml(res.recomputed_sha256)}</span>
      `;
    } else {
      box.className = "alert-box alert-red";
      box.innerHTML = `
        <strong>⚠ ${escapeHtml(res.alert_code || "HASH_MISMATCH_SECURITY_ALERT")}</strong><br/>
        <span class="mono" style="font-size: 11px;">Anchored: ${escapeHtml(res.anchored_sha256)}<br/>Recomputed: ${escapeHtml(res.recomputed_sha256)}</span>
      `;
    }
  } catch (err) {
    box.className = "alert-box alert-red";
    box.textContent = err.detail || err.message || "Verification failed.";
    box.classList.remove("hidden");
  }
}

async function handleSimulateTamper() {
  if (!appState.activeAuditTxId) {
    showToast("Save or select an approved DART record first.", "error");
    return;
  }
  const box = el("auditVerifyResultBox");
  try {
    const res = await anaApi.simulateTamper({ txId: appState.activeAuditTxId });
    box.classList.remove("hidden");
    if (res.alert_triggered) {
      box.className = "alert-box alert-red";
      box.innerHTML = `
        <strong>⚠ EXPECTED: SIMULATED CHANGE REJECTED</strong><br/>
        Only a temporary copy was changed; the saved payload was not modified.<br/>
        <span class="mono" style="font-size: 11px;">
          On-Chain: ${escapeHtml(res.on_chain_sha256 || "--")}<br/>
          Changed copy: ${escapeHtml(res.recomputed_sha256 || "--")}
        </span>
      `;
    } else {
      box.className = "alert-box alert-green";
      box.innerHTML = `
        <strong>NO TAMPER DETECTED</strong><br/>
        The payload still matches its anchored hash.
      `;
    }
  } catch (err) {
    box.className = "alert-box alert-red";
    box.textContent = err.detail || err.message || "Tamper simulation failed.";
    box.classList.remove("hidden");
  }
}

/* ==================== STAGE 4: PDSA / NASA-TLX / SUS EVALUATION ==================== */

function renderPdsaFooter() {
  const nasa = computeNasaTlx(appState.evalState.nasa);
  const sus = computeSusScore(appState.evalState.sus);
  el("footerGaugeSlot").innerHTML = buildGaugeSvg(nasa);
  el("footerNasaScore").textContent = `${nasa}`;
  el("footerSusScore").textContent = `${sus}`;
}

function renderEvaluationView() {
  const nasa = computeNasaTlx(appState.evalState.nasa);
  const sus = computeSusScore(appState.evalState.sus);

  el("evalBigGauge").innerHTML = buildGaugeSvg(nasa);
  el("evalNasaTotal").textContent = `${nasa} / 100`;
  el("evalSusTotal").textContent = `${sus}`;

  const pill = el("evalSusBenchmarkPill");
  if (sus > 80) {
    pill.textContent = "MEETS TARGET (> 80)";
    pill.className = "pill pill-green";
  } else {
    pill.textContent = "BELOW TARGET (≤ 80)";
    pill.className = "pill pill-amber";
  }

  const nasaBox = el("nasaSubscalesContainer");
  nasaBox.innerHTML = "";
  for (const sub of NASA_SUBSCALES) {
    const entry = appState.evalState.nasa[sub.key];
    const row = document.createElement("div");
    row.className = "slider-row";
    row.innerHTML = `
      <div>
        <div style="font-size: 12.5px; font-weight: 700;">${escapeHtml(sub.label)}</div>
        <div style="font-size: 11px; color: var(--text-muted);">${escapeHtml(sub.hint)}</div>
      </div>
      <input type="range" min="0" max="100" step="5" value="${entry.rating}" data-nasa-rating="${sub.key}" />
      <span class="mono" style="font-weight: 700; text-align: right;">${entry.rating}</span>
      <label style="font-size: 11px; display: flex; align-items: center; gap: 3px;">
        Wt:
        <input type="number" min="0" max="5" value="${entry.weight}" data-nasa-weight="${sub.key}" style="width: 40px; padding: 2px 4px; border: 1px solid var(--border-strong); border-radius: 4px;" />
      </label>
    `;
    nasaBox.appendChild(row);
  }

  nasaBox.querySelectorAll("[data-nasa-rating]").forEach((input) => {
    input.addEventListener("input", () => {
      const key = input.dataset.nasaRating;
      appState.evalState.nasa[key].rating = Number(input.value);
      appState.evalState = saveEvaluationState(appState.evalState);
      renderEvaluationView();
      renderPdsaFooter();
    });
  });

  nasaBox.querySelectorAll("[data-nasa-weight]").forEach((input) => {
    input.addEventListener("change", () => {
      const key = input.dataset.nasaWeight;
      appState.evalState.nasa[key].weight = Math.max(0, Math.min(5, Number(input.value) || 0));
      appState.evalState = saveEvaluationState(appState.evalState);
      renderEvaluationView();
      renderPdsaFooter();
    });
  });

  const susBox = el("susQuestionsContainer");
  susBox.innerHTML = "";
  SUS_QUESTIONS.forEach((question, idx) => {
    const currentVal = appState.evalState.sus[idx];
    const row = document.createElement("div");
    row.className = "sus-item-row";

    const text = document.createElement("div");
    text.textContent = `${idx + 1}. ${question}`;

    const group = document.createElement("div");
    group.className = "likert-group";
    for (let score = 1; score <= 5; score += 1) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `likert-btn ${currentVal === score ? "selected" : ""}`;
      btn.textContent = String(score);
      btn.addEventListener("click", () => {
        appState.evalState.sus[idx] = score;
        appState.evalState = saveEvaluationState(appState.evalState);
        renderEvaluationView();
        renderPdsaFooter();
      });
      group.appendChild(btn);
    }

    row.appendChild(text);
    row.appendChild(group);
    susBox.appendChild(row);
  });
}

/* ==================== HEALTH POLLING ==================== */

async function refreshSystemStatus() {
  try {
    await anaApi.health();
    el("networkDot").className = "status-dot online";
    el("networkStatusText").textContent = "ONLINE";
  } catch {
    el("networkDot").className = "status-dot offline";
    el("networkStatusText").textContent = "OFFLINE";
  }

  try {
    const edge = await anaApi.edgeStatus();
    const count = Number(edge.pending_count || 0);
    el("edgeCacheText").textContent = count > 0 ? `QUEUED (${count})` : "BUFFER EMPTY (0)";
  } catch {
    el("edgeCacheText").textContent = "BUFFER EMPTY (0)";
  }
}

/* ==================== EVENT WIRING ==================== */

function wireEvents() {
  // Nurse identity selector
  el("nurseSelect").addEventListener("change", (e) => {
    const val = e.target.value;
    if (val === "__custom__") {
      el("customNurseInput").classList.remove("hidden");
      el("customNurseInput").focus();
    } else {
      el("customNurseInput").classList.add("hidden");
      appState.nurseId = val;
      renderChromeAndBanner();
    }
  });

  el("customNurseInput").addEventListener("change", (e) => {
    const val = e.target.value.trim();
    if (val) {
      appState.nurseId = val;
      renderChromeAndBanner();
    }
  });

  // Sidebar navigation
  document.querySelectorAll("[data-nav]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.nav;
      if (!isUnlocked() && ["scribe", "rag", "fhir"].includes(target)) {
        appState.activeNav = "dashboard";
        renderNavigationView();
        showGateAlert("Locked: Anchor a patient MRN first before accessing clinical charting, RAG, or FHIR.", "amber");
        return;
      }
      appState.activeNav = target;
      renderNavigationView();
    });
  });

  el("openPdsaTabBtn").addEventListener("click", () => {
    appState.activeNav = "pdsa";
    renderNavigationView();
  });

  // Demo MRN pills
  document.querySelectorAll("[data-fill-mrn]").forEach((btn) => {
    btn.addEventListener("click", () => {
      el("manualMrnInput").value = btn.dataset.fillMrn;
      const enc = btn.dataset.fillEnc || "INPATIENT";
      appState.encounterType = enc;
      document.querySelectorAll("[data-enc-type]").forEach((b) => {
        b.classList.toggle("active", b.dataset.encType === enc);
      });
    });
  });

  document.querySelectorAll("[data-enc-type]").forEach((btn) => {
    btn.addEventListener("click", () => {
      appState.encounterType = btn.dataset.encType;
      document.querySelectorAll("[data-enc-type]").forEach((b) => {
        b.classList.toggle("active", b.dataset.encType === appState.encounterType);
      });
    });
  });

  el("manualAnchorBtn").addEventListener("click", handleManualAnchor);

  // Verbal anchor
  document.querySelectorAll("[data-verbal-sample]").forEach((btn) => {
    btn.addEventListener("click", () => {
      el("verbalAnchorInput").value = btn.dataset.verbalSample;
    });
  });

  el("verbalAnchorBtn").addEventListener("click", () => handleVerbalAnchor());

  el("gateRecordBtn").addEventListener("click", async () => {
    try {
      await gateRecorder.start();
    } catch (err) {
      showGateAlert(err.message, "red");
    }
  });

  el("gateStopBtn").addEventListener("click", async () => {
    try {
      const res = await gateRecorder.stop();
      if (res?.base64) {
        await handleVerbalAnchor({ audioBase64: res.base64 });
      }
    } catch (err) {
      showGateAlert(err.message, "red");
    }
  });

  // Onboarding Gate Camera & Image upload
  el("gateStartCameraBtn").addEventListener("click", async () => {
    try {
      await gateCamera.start();
      el("gateCameraVideo").classList.remove("hidden");
      el("gateCameraPreview").classList.add("hidden");
      el("gateCameraPlaceholder").classList.add("hidden");
      el("gateCaptureBtn").classList.remove("hidden");
      el("gateStopCameraBtn").classList.remove("hidden");
    } catch (err) {
      showGateAlert(err.message, "red");
    }
  });

  el("gateStopCameraBtn").addEventListener("click", () => {
    gateCamera.stop();
    el("gateCameraVideo").classList.add("hidden");
    el("gateCaptureBtn").classList.add("hidden");
    el("gateStopCameraBtn").classList.add("hidden");
    el("gateCameraPlaceholder").classList.remove("hidden");
  });

  el("gateCaptureBtn").addEventListener("click", async () => {
    try {
      const { dataUrl, base64 } = gateCamera.captureFrameBase64();
      el("gateCameraPreview").src = dataUrl;
      el("gateCameraPreview").classList.remove("hidden");
      el("gateCameraVideo").classList.add("hidden");
      await queueVisionImage(base64, el("gateCaptureType").value);
    } catch (err) {
      showGateAlert(err.message, "red");
    }
  });

  el("gateImageUpload").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const base64 = await blobToBase64(file);
      el("gateCameraPreview").src = URL.createObjectURL(file);
      el("gateCameraPreview").classList.remove("hidden");
      el("gateCameraPlaceholder").classList.add("hidden");
      await queueVisionImage(base64, el("gateCaptureType").value);
    } finally {
      e.target.value = "";
    }
  });

  // Panel A & B Subtabs
  document.querySelectorAll("[data-panel-a-tab]").forEach((btn) => {
    btn.addEventListener("click", () => setPanelATab(btn.dataset.panelATab));
  });
  document.querySelectorAll("[data-panel-b-tab]").forEach((btn) => {
    btn.addEventListener("click", () => setPanelBTab(btn.dataset.panelBTab));
  });

  // Stage 2 Ambient Scribe
  document.querySelectorAll("[data-scribe-sample]").forEach((btn) => {
    btn.addEventListener("click", () => {
      el("scribeTextInput").value = btn.dataset.scribeSample;
    });
  });

  el("stageIngestBtn").addEventListener("click", () => handleIngestObservation());

  const scribeAudioUpload = el("scribeAudioUpload");
  if (scribeAudioUpload) {
    scribeAudioUpload.addEventListener("change", async (event) => {
      const input = event.currentTarget;
      const file = input.files?.[0];
      if (!file) return;
      try {
        if (!isUnlocked()) {
          showToast("Anchor a patient before uploading clinical audio.", "error");
          return;
        }
        if (!file.size) {
          showToast("Choose a non-empty audio file.", "error");
          return;
        }
        if (file.size > 35 * 1024 * 1024) {
          showToast("Demo audio files must be 35 MB or smaller.", "error");
          return;
        }
        const stageButton = el("stageIngestBtn");
        stageButton.disabled = true;
        el("scribeStatusBadge").textContent = "Preparing audio upload...";
        pendingScribeAudioPromise = blobToBase64(file);
        pendingScribeAudioBase64 = await pendingScribeAudioPromise;
        el("scribeTranscriptOutput").value = "";
        el("scribeStatusBadge").textContent = `Audio ready: ${file.name}. Click Stage Clinical Observation to process.`;
        showToast("Audio loaded. Click Stage Clinical Observation to transcribe and stage it.", "success");
      } catch (err) {
        pendingScribeAudioBase64 = null;
        pendingScribeAudioPromise = null;
        showToast(err.message, "error");
      } finally {
        el("stageIngestBtn").disabled = !isUnlocked();
        input.value = "";
      }
    });
  }

  el("scribeRecordBtn").addEventListener("click", async () => {
    try {
      await scribeRecorder.start();
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  el("scribeStopBtn").addEventListener("click", async () => {
    try {
      const res = await scribeRecorder.stop();
      if (res?.base64) {
        pendingScribeAudioBase64 = res.base64;
        pendingScribeAudioPromise = null;
        el("scribeTranscriptOutput").value = "";
        el("scribeStatusBadge").textContent = "Recording ready. Click Stage Clinical Observation to process.";
      }
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  // Stage 2 Cockpit Camera & Upload
  el("cockpitStartCameraBtn").addEventListener("click", async () => {
    try {
      await cockpitCamera.start();
      el("cockpitCameraVideo").classList.remove("hidden");
      el("cockpitCameraPreview").classList.add("hidden");
      el("cockpitCameraPlaceholder").classList.add("hidden");
      el("cockpitCaptureBtn").classList.remove("hidden");
      el("cockpitStopCameraBtn").classList.remove("hidden");
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  el("cockpitStopCameraBtn").addEventListener("click", () => {
    cockpitCamera.stop();
    el("cockpitCameraVideo").classList.add("hidden");
    el("cockpitCaptureBtn").classList.add("hidden");
    el("cockpitStopCameraBtn").classList.add("hidden");
    el("cockpitCameraPlaceholder").classList.remove("hidden");
  });

  el("cockpitCaptureBtn").addEventListener("click", async () => {
    try {
      const { dataUrl, base64 } = cockpitCamera.captureFrameBase64();
      el("cockpitCameraPreview").src = dataUrl;
      el("cockpitCameraPreview").classList.remove("hidden");
      el("cockpitCameraVideo").classList.add("hidden");
      await queueVisionImage(base64, el("cockpitCaptureType").value);
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  el("cockpitImageUpload").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const base64 = await blobToBase64(file);
      el("cockpitCameraPreview").src = URL.createObjectURL(file);
      el("cockpitCameraPreview").classList.remove("hidden");
      el("cockpitCameraPlaceholder").classList.add("hidden");
      await queueVisionImage(base64, el("cockpitCaptureType").value);
    } finally {
      e.target.value = "";
    }
  });

  // Add DART item buttons
  document.querySelectorAll("[data-add-btn]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!isUnlocked()) return;
      const sec = btn.dataset.addBtn;
      const input = document.querySelector(`[data-add-input="${sec}"]`);
      const text = input?.value.trim();
      if (!text) return;
      const draft = ensureStagedDart();
      draft[sec].push({ text, confidence: 0.95, status: "GREEN" });
      input.value = "";
      renderDartEditor();
      renderChromeAndBanner();
    });
  });

  // Save & End buttons
  el("approveSaveBtn").addEventListener("click", handleApproveAndSave);
  el("headerSaveBtn").addEventListener("click", handleApproveAndSave);
  el("endSessionBtn").addEventListener("click", handleEndSession);
  el("headerEndBtn").addEventListener("click", handleEndSession);

  // RAG & FHIR
  document.querySelectorAll("[data-rag-sample]").forEach((btn) => {
    btn.addEventListener("click", () => {
      el("ragQueryInput").value = btn.dataset.ragSample;
      if (isUnlocked()) handleRagQuery();
    });
  });
  el("ragQueryBtn").addEventListener("click", handleRagQuery);
  el("refreshFhirBtn").addEventListener("click", loadFhirSnapshot);

  // Tier 5 Audit
  el("refreshLedgerBtn").addEventListener("click", refreshAuditLedger);
  el("verifyIntegrityBtn").addEventListener("click", handleVerifyIntegrity);
  el("simulateTamperBtn").addEventListener("click", handleSimulateTamper);

  // Receipt Modal
  el("receiptCloseBtn").addEventListener("click", closeSaveReceiptModal);
  el("receiptVerifyBtn").addEventListener("click", async () => {
    closeSaveReceiptModal();
    await handleVerifyIntegrity();
  });
  el("receiptEndSessionBtn").addEventListener("click", handleEndSession);

  // Evaluation Export/Reset
  el("exportEvalJsonBtn").addEventListener("click", () => exportEvaluationJson(appState.evalState));
  el("exportEvalCsvBtn").addEventListener("click", () => exportEvaluationCsv(appState.evalState));
  el("resetEvalBtn").addEventListener("click", () => {
    localStorage.removeItem("ana_hci_evaluation_v1");
    appState.evalState = loadEvaluationState();
    renderEvaluationView();
    renderPdsaFooter();
    showToast("Evaluation metrics reset to defaults.", "info");
  });
}

/* ==================== BOOTSTRAP ==================== */

document.addEventListener("DOMContentLoaded", () => {
  initMedia();
  wireEvents();
  renderAll();
  refreshSystemStatus();
  refreshAuditLedger();
});
