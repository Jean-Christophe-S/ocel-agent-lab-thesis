import type { ProcessCandidate } from "../types";

interface CandidateProcessCardsProps {
  candidates: ProcessCandidate[];
  selectedCandidateId: string;
  selectable: boolean;
  onSelectCandidate: (candidateId: string) => void;
}

export function CandidateProcessCards({
  candidates,
  onSelectCandidate,
  selectable,
  selectedCandidateId,
}: CandidateProcessCardsProps) {
  if (candidates.length === 0) {
    return (
      <section className="panel">
        <div className="panel-heading">
          <h3>Agent 1 candidate processes</h3>
        </div>
        <p className="empty-state">No candidate process artifact loaded.</p>
      </section>
    );
  }

  return (
    <section className="candidate-section">
      <div className="panel-heading">
        <h3>Agent 1 candidate processes</h3>
        <span className="muted">{candidates.length} candidates</span>
      </div>
      <div className="candidate-grid">
        {candidates.map((candidate) => {
          const candidateId = candidate.candidate_id ?? candidate.name;
          const selected = selectedCandidateId === candidateId;
          return (
            <article
              className={selected ? "candidate-card selected" : "candidate-card"}
              key={candidateId}
            >
              <div className="candidate-card-body">
                <div className="candidate-card-header">
                  <div>
                    <h4>{candidate.name}</h4>
                    <p>{candidate.description}</p>
                  </div>
                  <span className="confidence">
                    {Math.round(candidate.confidence * 100)}%
                  </span>
                </div>

                <FieldList label="Relevant tables" values={candidate.relevant_tables} />
                <FieldList label="Object types" values={candidate.main_object_types} />
                <FieldList label="Event types" values={candidate.possible_event_types} />
                <FieldList label="Assumptions" values={candidate.assumptions} />
                <FieldList label="Risks" values={candidate.risks} />
              </div>

              {/* This action appears only for a paused manual-selection run. */}
              {selectable ? (
                <div className="candidate-card-actions">
                  <button
                    className="secondary-button candidate-select-button"
                    onClick={() => onSelectCandidate(candidateId)}
                    type="button"
                  >
                    {selected ? "Selected" : "Select"}
                  </button>
                </div>
              ) : null}
            </article>
          );
        })}
      </div>
    </section>
  );
}

function FieldList({ label, values }: { label: string; values: string[] }) {
  return (
    <div className="field-list">
      <span>{label}</span>
      {values.length === 0 ? (
        <p className="muted">None</p>
      ) : (
        <div className="tag-row">
          {values.map((value) => (
            <span className="tag" key={value}>
              {value}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
