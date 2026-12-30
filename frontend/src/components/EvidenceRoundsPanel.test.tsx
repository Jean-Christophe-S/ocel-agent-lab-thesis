import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import type { EvidenceRoundDetailResponse } from "../types";
import {
  EvidenceRoundDetailView,
  EvidenceRoundsPanel,
} from "./EvidenceRoundsPanel";
import { evidenceRoundSummary } from "./evidenceRoundSummary";

describe("Evidence round observability", () => {
  it("explains reused evidence without claiming another database query", () => {
    const round = {
      stage: "agent_3" as const, round_id: "decision-02", round_number: 2,
      status: "completed" as const, need_count: 1, request_count: 0,
      evidence_count: 3, started_at: "2026-10-09T10:00:00Z",
    };
    expect(evidenceRoundSummary(round)).toContain("Saved evidence interpretation");
    expect(evidenceRoundSummary(round)).toContain("no new database queries");
    expect(evidenceRoundSummary({ ...round, evidence_count: 0 })).toBe(
      "Planning check · no new database evidence or queries"
    );
    expect(evidenceRoundSummary({ ...round, evidence_count: 0, status: "interrupted" })).toBe("0 probes · 0 evidence items");
  });
  it("keeps statistics, assessments, interpretations and decisions separate", () => {
    const detail: EvidenceRoundDetailResponse = {
      run_id: "run-1",
      stage: "agent_1",
      round: {
        stage: "agent_1",
        round_id: "agent1-evidence-round-01",
        round_number: 1,
        status: "completed",
        need_count: 1,
        request_count: 1,
        evidence_count: 1,
        started_at: "2026-08-26T10:00:00Z",
        completed_at: "2026-08-26T10:00:01Z",
      },
      questions: [
        {
          question: "Does the candidate key cover the selected table?",
          rationale: "Resolve candidate identity.",
          triggering_issue_ids: ["issue-1"],
        },
      ],
      probes: [{ probe_type: "candidate_key", tier: 2 }],
      controller_proofs: [{
        origin: "deterministic_controller",
        probe_type: "join_cardinality",
        status: "deferred_hard_budget",
        unmet_reason: "Ordinary requests retain their full hard-resource admission.",
      }],
      statistical_summaries: [{ metrics: { duplicate_count: 0 } }],
      assessments: [],
      interpretations: [],
      decisions: [{ action: "revise_candidate", resolved: true }],
      resource_usage: {
        queries: 1,
        rows: 2,
        bytes: 42,
        database_milliseconds: 3,
        prompt_tokens: 0,
        provider_calls: 0,
        cells: 4,
      },
      cache: { hits: 0, misses: 1 },
      provider: {
        calls: 0,
        prompt_tokens: 0,
        actual_cost_usd: 0,
      },
      policy_snapshot: { max_queries_per_run: 12 },
      budget_ledger: { stop_reason: null },
    };

    const markup = renderToStaticMarkup(
      <EvidenceRoundDetailView detail={detail} />
    );

    expect(markup).toContain("Statistical summaries");
    expect(markup).toContain("Mechanical assessments");
    expect(markup).toContain("LLM interpretations");
    expect(markup).toContain("Evidence decisions");
    expect(markup).toContain("Source association proofs");
    expect(markup).toContain("deterministic_controller");
    expect(markup).toContain("Ordinary requests retain");
    expect(markup).toContain("add no LLM calls");
    expect(markup).toContain("0 hit / 1 miss");
    expect(markup).toContain("Raw probe rows are intentionally not exposed");
    expect(markup).not.toContain("bounded_samples");
  });

  it("keeps the evidence panel compatible with no selected run", () => {
    const markup = renderToStaticMarkup(<EvidenceRoundsPanel run={null} />);

    expect(markup).toContain("Evidence rounds");
    expect(markup).toContain("Select a run");
  });
});
