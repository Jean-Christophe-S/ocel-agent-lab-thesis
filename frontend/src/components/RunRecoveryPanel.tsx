import { useState } from "react";
import { getRecoveryStatus, proposeReview, recoverWorkflowRun, type ReviewProposal, type WorkflowJob } from "../api";
import type { WorkflowRunState } from "../types";

export function RunRecoveryPanel({ run, onRecoveryStarted }: {
  run: WorkflowRunState; onRecoveryStarted: (job: WorkflowJob) => void | Promise<void>;
}) {
  const [feedback, setFeedback] = useState("");
  const [proposal, setProposal] = useState<ReviewProposal | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [acknowledged, setAcknowledged] = useState(false);
  const [interrupted, setInterrupted] = useState(false);
  const planningReview = Boolean(run.output_paths?.planning_review) ||
    (run.current_step === "agent_3_evidence" && Boolean(run.output_paths?.agent_3_evidence_checkpoint) && !run.output_paths?.extraction_blueprint);
  const remainingAttempts = Math.max(0, 2 - (run.recovery_depth ?? 0));
  if (!["failed", "waiting_for_review", "cancelled", "running"].includes(run.status)) return null;
  if (run.status === "running" && !interrupted) return <section className="panel">
    <button onClick={() => { void getRecoveryStatus(run.run_id).then((result) => {
      setInterrupted(result.available && result.interrupted);
      setError(result.interrupted ? null : "This run has no interrupted job receipt.");
    }).catch((caught: unknown) => setError(String(caught))); }}>Check for an interrupted job</button>
    {error && <p>{error}</p>}
  </section>;

  async function act(action: "propose" | "resume" | "auto") {
    setBusy(true); setError(null);
    try {
      if (action === "propose") setProposal(await proposeReview(run.run_id, feedback));
      else await onRecoveryStarted(await recoverWorkflowRun(run.run_id, action === "auto" ? undefined : proposal?.proposal_id, action === "auto", feedback));
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Recovery failed");
    } finally { setBusy(false); }
  }
  return <section className="panel">
    <h2>{run.status === "waiting_for_review" ? "Review required" : "Recover saved work"}</h2>
    <p>The previous attempt stays unchanged. Recovery creates a linked run from its saved process or blueprint and validates the result again.</p>
    <p>{remainingAttempts} of 2 recovery attempts remaining in this run lineage.</p>
    {remainingAttempts === 0 && <p>Recovery limit reached. Resolve the reported cause before starting a new run.</p>}
    {run.failure_reason && <p>{run.failure_reason}</p>}
    {(Boolean(run.output_paths?.extraction_blueprint) || planningReview) && <>
      <label>Additional domain information (optional)
        <textarea value={feedback} maxLength={4000} disabled={busy}
          onChange={(event) => { setFeedback(event.target.value); setProposal(null); }} />
      </label>
      <button disabled={busy || remainingAttempts === 0} onClick={() => void act("propose")}>
        Diagnose and propose repair (LLM call)
      </button>
    </>}
    {planningReview && !proposal && <p>The agent can diagnose the saved planning draft and diagnostics without a technical description from you. Domain information is only needed when the source leaves a genuine semantic choice unresolved.</p>}
    {proposal && <>
      <p>{proposal.explanation}</p>
      <pre>{JSON.stringify(proposal.plan, null, 2)}</pre>
      <p>Inspect the fields and evidence above before applying this proposal.</p>
    </>}
    <label><input type="checkbox" checked={acknowledged} disabled={busy}
      onChange={(event) => setAcknowledged(event.target.checked)} />
      I approve this new attempt and any additional LLM cost{proposal ? " and the displayed correction" : ""}.
    </label>
    {(Boolean(run.output_paths?.extraction_blueprint) || planningReview) && <button
      disabled={busy || !acknowledged || remainingAttempts === 0 || !run.output_paths?.process_selection}
      onClick={() => void act("auto")}>
      Diagnose, repair and continue automatically
    </button>}
    <button disabled={busy || (planningReview && !proposal) || remainingAttempts === 0 || !acknowledged || !run.output_paths?.process_selection || Boolean(proposal && !proposal.plan.operations.length)}
      onClick={() => void act("resume")}>
      {busy ? "Working…" : proposal ? "Apply reviewed correction and continue" : "Continue from saved checkpoint"}
    </button>
    {!run.output_paths?.process_selection && <p>No accepted process checkpoint is available. Start a new run.</p>}
    {error && <p className="error-message">{error}</p>}
  </section>;
}
