import { useEffect, useRef, useState } from "react";

import { getWorkflowRunArtifact } from "../api";
import type { ProcessCandidate, ProcessCandidateList } from "../types";
import { CandidateProcessCards } from "./CandidateProcessCards";

interface CandidateProcessPanelProps {
  runId: string | null;
  artifactAvailable: boolean;
  inlineCandidates: ProcessCandidateList | null | undefined;
  selectedCandidateId: string;
  selectable: boolean;
  onSelectCandidate: (candidateId: string) => void;
}

export function CandidateProcessPanel(props: CandidateProcessPanelProps) {
  // A different run owns a fresh cache; late responses cannot populate its panel.
  return <RunCandidatePanel key={props.runId ?? "no-run"} {...props} />;
}

function RunCandidatePanel({
  runId,
  artifactAvailable,
  inlineCandidates,
  ...cardProps
}: CandidateProcessPanelProps) {
  const [loadedCandidates, setLoadedCandidates] = useState<ProcessCandidate[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const requestRef = useRef<AbortController | null>(null);

  useEffect(() => () => requestRef.current?.abort(), []);

  async function loadCandidates() {
    if (!runId || requestRef.current) return;
    const request = new AbortController();
    requestRef.current = request;
    setLoading(true);
    setError(null);
    try {
      const artifact = await getWorkflowRunArtifact(runId, "process_candidates", request.signal);
      const candidates = readCandidateCards(artifact.value);
      if (!request.signal.aborted) setLoadedCandidates(candidates);
    } catch (cause) {
      if (!request.signal.aborted) {
        setError(cause instanceof Error ? cause.message : "Failed to load candidates.");
      }
    } finally {
      if (!request.signal.aborted) {
        requestRef.current = null;
        setLoading(false);
      }
    }
  }

  // Manual-selection responses already contain candidates and take precedence.
  const candidates = inlineCandidates?.candidates ?? loadedCandidates;
  const canLoad = Boolean(runId && artifactAvailable && !inlineCandidates);

  return (
    <div aria-busy={loading}>
      {candidates?.length ? <CandidateProcessCards candidates={candidates} {...cardProps} /> : null}
      {canLoad || !candidates?.length ? (
        <section className="panel">
          {!candidates?.length ? (
            <div className="panel-heading"><h3>Agent 1 candidate processes</h3></div>
          ) : null}
          {!candidates?.length ? (
            <p className="empty-state">
              {!runId ? "Select a run to inspect its candidates."
                : candidates !== null ? "This artifact contains no process candidates."
                : !artifactAvailable ? "No candidate process artifact is available for this run yet."
                : "Candidates are loaded on demand to keep the run view fast."}
            </p>
          ) : null}
          {canLoad ? (
            <button className="secondary-button" disabled={loading} onClick={loadCandidates} type="button">
              {loading ? "Loading candidates…" : error ? "Retry loading candidates"
                : loadedCandidates !== null ? "Refresh candidates" : "Load candidates"}
            </button>
          ) : null}
          {loading ? <p role="status">Loading saved Agent 1 candidates…</p> : null}
          {error ? <p className="error-message" role="alert">{error}</p> : null}
        </section>
      ) : null}
    </div>
  );
}

function readCandidateCards(value: unknown): ProcessCandidate[] {
  const candidates = value && typeof value === "object" && "candidates" in value
    ? value.candidates : null;
  // Validate the fields rendered by the cards so malformed artifacts are retryable.
  if (!Array.isArray(candidates) || !candidates.every((candidate: unknown) => {
    if (!candidate || typeof candidate !== "object") return false;
    const fields = candidate as Record<string, unknown>;
    return typeof fields.name === "string" && typeof fields.description === "string"
      && typeof fields.confidence === "number" && Number.isFinite(fields.confidence)
      && (fields.candidate_id == null || typeof fields.candidate_id === "string")
      && ["relevant_tables", "main_object_types", "possible_event_types", "assumptions", "risks"]
        .every((key) => Array.isArray(fields[key]) && fields[key].every((item) => typeof item === "string"));
  })) {
    throw new Error("The saved candidate artifact has an invalid format.");
  }
  return candidates as ProcessCandidate[];
}
