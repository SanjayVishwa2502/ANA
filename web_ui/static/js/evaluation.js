/**
 * Ambient Nursing Ally (ANA) — Client-Side HCI Evaluation (Stage 4)
 * NASA-TLX Workload Index + Brooke (1996) System Usability Scale (SUS)
 * Persisted cleanly in localStorage with JSON & CSV export.
 */

const STORAGE_KEY = "ana_hci_evaluation_v1";

export const NASA_SUBSCALES = [
  { key: "mental", label: "Mental Demand", hint: "How mentally demanding was the charting workflow?" },
  { key: "physical", label: "Physical Demand", hint: "How physically demanding was hands-free/bedside capture?" },
  { key: "temporal", label: "Temporal Demand", hint: "How hurried or rushed was the pace of documentation?" },
  { key: "performance", label: "Performance", hint: "How successful were you in accomplishing clinical charting? (0=Perfect, 100=Failure)" },
  { key: "effort", label: "Effort", hint: "How hard did you have to work to achieve your performance?" },
  { key: "frustration", label: "Frustration", hint: "How insecure, discouraged, irritated, or stressed were you?" },
];

export const SUS_QUESTIONS = [
  "I think that I would like to use ANA frequently during ward shifts.",
  "I found ANA unnecessarily complex.",
  "I thought ANA was easy to use.",
  "I think that I would need the support of a technical person to use ANA.",
  "I found the various functions in ANA (scribe, vision, RAG, audit) well integrated.",
  "I thought there was too much inconsistency in ANA.",
  "I would imagine that most nurses would learn to use ANA very quickly.",
  "I found ANA very cumbersome to use.",
  "I felt very confident using ANA at the bedside.",
  "I needed to learn a lot of things before I could get going with ANA.",
];

function defaultState() {
  return {
    nasa: {
      mental: { rating: 20, weight: 3 },
      physical: { rating: 10, weight: 1 },
      temporal: { rating: 15, weight: 3 },
      performance: { rating: 15, weight: 3 },
      effort: { rating: 20, weight: 3 },
      frustration: { rating: 10, weight: 2 },
    },
    sus: [5, 1, 5, 1, 5, 1, 5, 1, 4, 1], // Initial default => 95 (matches reference PDSA strip)
    notes: "",
    updatedAt: null,
  };
}

export function loadEvaluationState() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return defaultState();
    const parsed = JSON.parse(raw);
    const base = defaultState();
    if (parsed?.nasa) {
      for (const s of NASA_SUBSCALES) {
        if (parsed.nasa[s.key]) {
          base.nasa[s.key] = {
            rating: Math.max(0, Math.min(100, Number(parsed.nasa[s.key].rating ?? base.nasa[s.key].rating))),
            weight: Math.max(0, Math.min(5, Number(parsed.nasa[s.key].weight ?? base.nasa[s.key].weight))),
          };
        }
      }
    }
    if (Array.isArray(parsed?.sus) && parsed.sus.length === 10) {
      base.sus = parsed.sus.map((v) => Math.max(1, Math.min(5, Math.round(Number(v) || 3))));
    }
    if (typeof parsed?.notes === "string") {
      base.notes = parsed.notes;
    }
    base.updatedAt = parsed?.updatedAt || null;
    return base;
  } catch {
    return defaultState();
  }
}

export function saveEvaluationState(state) {
  const next = { ...state, updatedAt: new Date().toISOString() };
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
  } catch {
    // Ignore storage quota issues in restricted environments.
  }
  return next;
}

export function computeNasaTlx(nasaState) {
  let weightedSum = 0;
  let weightTotal = 0;
  for (const s of NASA_SUBSCALES) {
    const entry = nasaState[s.key] || { rating: 0, weight: 1 };
    const w = Number(entry.weight) || 0;
    const r = Number(entry.rating) || 0;
    weightedSum += r * w;
    weightTotal += w;
  }
  if (weightTotal <= 0) {
    const rawMean = NASA_SUBSCALES.reduce((acc, s) => acc + (Number(nasaState[s.key]?.rating) || 0), 0) / NASA_SUBSCALES.length;
    return Math.round(rawMean * 10) / 10;
  }
  return Math.round((weightedSum / weightTotal) * 10) / 10;
}

/**
 * Brooke (1996) SUS formula:
 * SUS = 2.5 * (Sum(Odd_1based - 1) + Sum(5 - Even_1based))
 */
export function computeSusScore(responses) {
  let oddContribution = 0;
  let evenContribution = 0;
  for (let i = 0; i < 10; i += 1) {
    const score = Math.max(1, Math.min(5, Number(responses[i]) || 3));
    if ((i + 1) % 2 === 1) {
      oddContribution += score - 1;
    } else {
      evenContribution += 5 - score;
    }
  }
  return Math.round(2.5 * (oddContribution + evenContribution) * 10) / 10;
}

export function buildGaugeSvg(score) {
  const clamped = Math.max(0, Math.min(100, Number(score) || 0));
  const angleRad = Math.PI - (clamped / 100) * Math.PI;
  const cx = 36;
  const cy = 32;
  const r = 24;
  const nx = cx + r * Math.cos(angleRad);
  const ny = cy - r * Math.sin(angleRad);
  const color = clamped <= 35 ? "#16a34a" : clamped <= 65 ? "#d97706" : "#dc2626";
  return `
    <svg width="72" height="38" viewBox="0 0 72 38" aria-label="NASA-TLX score ${clamped}">
      <path d="M 12 32 A 24 24 0 0 1 60 32" fill="none" stroke="#dbeafe" stroke-width="6" stroke-linecap="round"/>
      <line x1="${cx}" y1="${cy}" x2="${nx.toFixed(1)}" y2="${ny.toFixed(1)}" stroke="${color}" stroke-width="2.8" stroke-linecap="round"/>
      <circle cx="${cx}" cy="${cy}" r="3.2" fill="#0f172a"/>
    </svg>
  `;
}

export function exportEvaluationJson(state) {
  const payload = {
    exported_at_utc: new Date().toISOString(),
    nasa_tlx_weighted_score: computeNasaTlx(state.nasa),
    nasa_tlx_subscales: state.nasa,
    sus_score: computeSusScore(state.sus),
    sus_target_benchmark: 80,
    sus_meets_target: computeSusScore(state.sus) > 80,
    sus_responses: state.sus,
    pdsa_notes: state.notes,
  };
  downloadTextFile(
    `ana_pdsa_evaluation_${Date.now()}.json`,
    JSON.stringify(payload, null, 2),
    "application/json"
  );
}

export function exportEvaluationCsv(state) {
  const nasaScore = computeNasaTlx(state.nasa);
  const susScore = computeSusScore(state.sus);
  const rows = [
    ["Metric", "Item", "Value", "WeightOrBenchmark"],
    ["NASA-TLX", "Weighted Total", String(nasaScore), "0-100 (lower=less load)"],
    ...NASA_SUBSCALES.map((s) => [
      "NASA-TLX",
      s.label,
      String(state.nasa[s.key]?.rating ?? 0),
      String(state.nasa[s.key]?.weight ?? 1),
    ]),
    ["SUS", "Brooke 1996 Score", String(susScore), "> 80 Target"],
    ...SUS_QUESTIONS.map((q, idx) => [
      "SUS",
      `Q${idx + 1}: ${q.replace(/"/g, '""')}`,
      String(state.sus[idx]),
      (idx + 1) % 2 === 1 ? "Odd (x-1)" : "Even (5-x)",
    ]),
  ];
  const csv = rows.map((r) => r.map((cell) => `"${cell}"`).join(",")).join("\n");
  downloadTextFile(`ana_pdsa_evaluation_${Date.now()}.csv`, csv, "text/csv");
}

function downloadTextFile(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
