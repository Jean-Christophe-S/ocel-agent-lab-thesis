interface ActivityItem {
  source: string;
  event_type: string;
  status: string;
  abstraction_rationale?: string | null;
}

interface ActivityReport {
  status?: string;
  counts?: Record<string, number>;
  items?: ActivityItem[];
}

const STATUS_LABELS: Record<string, string> = {
  raw_activity_preserved: "Raw activity labels kept",
  attribute_with_explicit_abstraction: "Raw attributes kept; activity choice explained",
  raw_attribute_preserved: "Raw attributes kept; activity choice needs review",
  unpreserved: "Source distinctions not retained",
};

export function ActivityPreservationSummary({ value }: { value: unknown }) {
  const report = value as ActivityReport | null;
  if (!report?.items?.length) return null;
  const lost = report.counts?.unpreserved ?? 0;
  return (
    <section className="panel" aria-label="Activity preservation">
      <h4>Activity preservation</h4>
      <p>
        {lost > 0
          ? `${lost} source-column mappings lose observed distinctions.`
          : "Observed source distinctions are retained in the mapped events."}
      </p>
      <p className="muted">
        Raw attributes keep the data; they do not add activities to the process graph.
        Counts refer to source columns per event mapping, not event or activity counts.
        Code meanings and full source coverage still need review.
      </p>
      <ul>
        {Object.entries(report.counts ?? {}).map(([status, count]) => (
          <li key={status}>{STATUS_LABELS[status] ?? status}: {count}</li>
        ))}
      </ul>
      <details>
        <summary>Inspect source columns and activity choices ({report.items.length})</summary>
        <ul>
          {report.items.map((item, index) => (
            <li key={`${item.event_type}:${item.source}:${index}`}>
              <strong>{item.source}</strong> → {item.event_type}: {STATUS_LABELS[item.status] ?? item.status}
              {item.abstraction_rationale ? ` — ${item.abstraction_rationale}` : ""}
            </li>
          ))}
        </ul>
      </details>
    </section>
  );
}
