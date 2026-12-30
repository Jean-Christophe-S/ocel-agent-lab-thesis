import type { EvidenceRoundOverview } from "../types";

export function evidenceRoundSummary(round: EvidenceRoundOverview): string {
  if (
    round.stage === "agent_3" &&
    round.request_count === 0 &&
    round.evidence_count === 0 &&
    round.need_count > 0 &&
    round.status === "completed"
  ) {
    return "Planning check · no new database evidence or queries";
  }
  return round.request_count === 0 && round.evidence_count > 0
    ? `Saved evidence interpretation · ${round.evidence_count} reused evidence items · no new database queries`
    : `${round.request_count} probes · ${round.evidence_count} evidence items`;
}
