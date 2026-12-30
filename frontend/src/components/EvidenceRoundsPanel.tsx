import { useEffect, useRef, useState } from "react";

import {
  getWorkflowRunEvidence,
  getWorkflowRunEvidenceRound,
} from "../api";
import type {
  EvidenceOverviewResponse,
  EvidenceRoundDetailResponse,
  EvidenceRoundOverview,
  JsonValue,
  WorkflowRunState,
} from "../types";
import { evidenceRoundSummary } from "./evidenceRoundSummary";

interface EvidenceRoundsPanelProps {
  run: WorkflowRunState | null;
}

export function EvidenceRoundsPanel({ run }: EvidenceRoundsPanelProps) {
  const runId = run?.run_id ?? null;
  const activeRunId = useRef(runId);
  const [overview, setOverview] = useState<EvidenceOverviewResponse | null>(null);
  const [overviewLoading, setOverviewLoading] = useState(false);
  const [overviewError, setOverviewError] = useState<string | null>(null);
  const [details, setDetails] = useState<
    Record<string, EvidenceRoundDetailResponse>
  >({});
  const [loadingDetail, setLoadingDetail] = useState<string | null>(null);
  const [detailErrors, setDetailErrors] = useState<Record<string, string>>({});
  const evidenceStageConfigured = Boolean(
    run?.progress?.stages.some(
      (stage) =>
        ["agent_1_evidence", "agent_3_evidence"].includes(stage.stage_id) &&
        stage.status !== "skipped"
    )
  );
  const evidenceAvailable = Boolean(
    run?.output_paths.agent_1_evidence_checkpoint ||
      run?.output_paths.agent_3_evidence_checkpoint ||
      evidenceStageConfigured
  );
  const evidenceStageActive = ["agent_1_evidence", "agent_3_evidence"].includes(
    run?.progress?.current_stage_id ?? ""
  );
  const evidenceProgressRevision = evidenceStageActive
    ? (run?.progress?.revision ?? 0)
    : 0;

  useEffect(() => {
    activeRunId.current = runId;
    setOverview(null);
    setOverviewError(null);
    setDetails({});
    setDetailErrors({});
    if (!runId || !evidenceAvailable) {
      setOverviewLoading(false);
      return;
    }
    let cancelled = false;
    setOverviewLoading(true);
    getWorkflowRunEvidence(runId)
      .then((value) => {
        if (!cancelled) {
          setOverview(value);
        }
      })
      .catch((error: unknown) => {
        if (!cancelled) {
          setOverviewError(
            error instanceof Error
              ? error.message
              : "Evidence rounds could not be loaded."
          );
        }
      })
      .finally(() => {
        if (!cancelled) {
          setOverviewLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [evidenceAvailable, evidenceProgressRevision, runId]);

  function loadDetail(round: EvidenceRoundOverview) {
    if (!runId) {
      return;
    }
    const key = roundKey(round);
    if (details[key] || loadingDetail === key) {
      return;
    }
    setLoadingDetail(key);
    setDetailErrors((current) => ({ ...current, [key]: "" }));
    getWorkflowRunEvidenceRound(runId, round.stage, round.round_id)
      .then((value) => {
        if (activeRunId.current === runId) {
          setDetails((current) => ({ ...current, [key]: value }));
        }
      })
      .catch((error: unknown) => {
        if (activeRunId.current === runId) {
          setDetailErrors((current) => ({
            ...current,
            [key]:
              error instanceof Error
                ? error.message
                : "Evidence round details could not be loaded.",
          }));
        }
      })
      .finally(() => {
        if (activeRunId.current === runId) {
          setLoadingDetail((current) => (current === key ? null : current));
        }
      });
  }

  return (
    <section className="panel evidence-rounds-panel">
      <div className="panel-heading">
        <h3>Evidence rounds</h3>
        <span className="muted">Collapsed · details load on demand</span>
      </div>
      {!run ? (
        <p className="empty-state">Select a run to inspect evidence rounds.</p>
      ) : !evidenceAvailable ? (
        <p className="empty-state">
          This run has no adaptive evidence artifacts. Legacy and feature-off
          runs remain fully readable.
        </p>
      ) : overviewLoading ? (
        <p className="empty-state">Loading evidence round index…</p>
      ) : overviewError ? (
        <p className="error-message">{overviewError}</p>
      ) : !overview?.stages.length ? (
        <p className="empty-state">No completed or interrupted evidence rounds.</p>
      ) : (
        <div className="evidence-stage-list">
          {overview.stages.map((stage) => (
            <section className="evidence-stage" key={stage.stage}>
              <div className="evidence-stage-heading">
                <strong>{formatStage(stage.stage)}</strong>
                <span className={`status-chip status-${stage.status}`}>
                  {humanize(stage.status)}
                </span>
                <span className="muted">
                  {stage.rounds.length} round{stage.rounds.length === 1 ? "" : "s"}
                  {stage.stop_reason
                    ? ` · stop: ${humanize(stage.stop_reason)}`
                    : ""}
                </span>
              </div>
              {stage.rounds.map((round) => {
                const key = roundKey(round);
                return (
                  <details
                    className="evidence-round"
                    key={key}
                    onToggle={(event) => {
                      if (event.currentTarget.open) {
                        loadDetail(round);
                      }
                    }}
                  >
                    <summary>
                      <span>
                        Round {round.round_number} · {humanize(round.status)}
                      </span>
                      <small>
                        {evidenceRoundSummary(round)}
                        {round.stop_reason
                          ? ` · stop: ${humanize(round.stop_reason)}`
                          : ""}
                      </small>
                    </summary>
                    {detailErrors[key] ? (
                      <p className="error-message">{detailErrors[key]}</p>
                    ) : loadingDetail === key && !details[key] ? (
                      <p className="empty-state">Loading round details…</p>
                    ) : details[key] ? (
                      <EvidenceRoundDetailView detail={details[key]} />
                    ) : null}
                  </details>
                );
              })}
            </section>
          ))}
        </div>
      )}
    </section>
  );
}

export function EvidenceRoundDetailView({
  detail,
}: {
  detail: EvidenceRoundDetailResponse;
}) {
  const usage = detail.resource_usage;
  const provider = detail.provider;
  return (
    <div className="evidence-round-detail">
      <dl className="evidence-metric-grid">
        <Metric label="Rows" value={usage.rows} />
        <Metric label="Bytes" value={usage.bytes} />
        <Metric label="DB time" value={`${usage.database_milliseconds ?? 0} ms`} />
        <Metric label="Queries" value={usage.queries} />
        <Metric label="Cache" value={`${detail.cache.hits ?? 0} hit / ${detail.cache.misses ?? 0} miss`} />
        <Metric label="Provider calls" value={provider.calls} />
        <Metric label="Prompt tokens" value={provider.prompt_tokens} />
        <Metric label="Actual cost" value={`$${formatCost(provider.actual_cost_usd)}`} />
      </dl>

      <EvidenceValueList
        empty="No explicit need was recorded for this deterministic profiling round."
        items={detail.questions}
        title="Question, rationale and trigger issues"
      />
      <EvidenceValueList
        empty="No probe metadata was recorded."
        items={detail.probes}
        title="Deterministic probes"
      />
      <EvidenceValueList
        empty="No deterministic statistical summary was produced."
        items={detail.statistical_summaries}
        title="Statistical summaries"
      />
      {(detail.controller_proofs?.length ?? 0) > 0 ? (
        <section className="evidence-value-section">
          <p className="muted">
            Deterministic controller work shares this existing round. These proof
            attempts add no LLM calls; acquired evidence is not automatically a
            certified association.
          </p>
          <EvidenceValueList
            empty="No supplemental association proofs."
            items={detail.controller_proofs ?? []}
            title="Source association proofs · controller origin and pending reasons"
          />
        </section>
      ) : null}
      <EvidenceValueList
        empty="No versioned mechanical assessment was produced; summaries are not silently interpreted."
        items={detail.assessments}
        title="Mechanical assessments"
      />
      <EvidenceValueList
        empty="No LLM interpretation was used in this round."
        items={detail.interpretations}
        title="LLM interpretations"
      />
      <EvidenceValueList
        empty="No decision was persisted for this round."
        items={detail.decisions}
        title="Evidence decisions"
      />

      <details className="evidence-budget-details">
        <summary>Evidence configuration and budget ledger</summary>
        <div className="evidence-budget-columns">
          <JsonBlock label="Policy snapshot" value={detail.policy_snapshot} />
          <JsonBlock label="Budget ledger" value={detail.budget_ledger} />
        </div>
      </details>
      <p className="evidence-boundary-note">
        Raw probe rows are intentionally not exposed in this observability view.
        Database evidence, deterministic statistics, assessment, interpretation,
        and decision remain separate artifacts.
      </p>
    </div>
  );
}

function EvidenceValueList({
  empty,
  items,
  title,
}: {
  empty: string;
  items: Array<Record<string, JsonValue>>;
  title: string;
}) {
  return (
    <section className="evidence-value-section">
      <h4>{title}</h4>
      {items.length ? (
        <div className="evidence-value-list">
          {items.map((item, index) => (
            <pre key={`${title}-${index}`}>
              <code>{JSON.stringify(item, null, 2)}</code>
            </pre>
          ))}
        </div>
      ) : (
        <p className="muted">{empty}</p>
      )}
    </section>
  );
}

function JsonBlock({ label, value }: { label: string; value: unknown }) {
  return (
    <section>
      <h5>{label}</h5>
      <pre>
        <code>{JSON.stringify(value, null, 2)}</code>
      </pre>
    </section>
  );
}

function Metric({ label, value }: { label: string; value: JsonValue | string | undefined }) {
  return (
    <div>
      <dt>{label}</dt>
      <dd>{String(value ?? 0)}</dd>
    </div>
  );
}

function roundKey(round: EvidenceRoundOverview): string {
  return `${round.stage}:${round.round_id}`;
}

function formatStage(stage: "agent_1" | "agent_3"): string {
  return stage === "agent_1" ? "Agent 1 evidence" : "Agent 3 evidence";
}

function humanize(value: string): string {
  return value.replace(/_/g, " ");
}

function formatCost(value: JsonValue | undefined): string {
  return typeof value === "number" ? value.toFixed(6) : "0.000000";
}
