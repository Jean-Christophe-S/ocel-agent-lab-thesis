import { useState } from "react";

interface CoverageItem {
  item_id: string;
  kind: string;
  status: string;
  source?: string;
  source_table?: string;
  target_table?: string;
  source_columns?: string[];
  target_columns?: string[];
  basis?: string;
  representation?: "direct_o2o" | "represented_via_events" | "unresolved";
  representation_kinds?: string[];
  needs_association_decision?: boolean;
  rationale?: string | null;
  evidence_references?: string[];
  usage_basis?: string | null;
  value_binding_roles?: string[];
  interpretation?: string;
  needs_focused_identity_probe?: boolean;
  identity_observation?: { focused_probe_completed?: boolean; distinct_sample_id_count?: number };
  inventory_kind?: string;
  source_prefix?: string;
  target_prefix?: string;
  array_path?: string;
}

interface CoverageReport {
  scope_tables?: string[];
  counts?: Record<string, Record<string, number>>;
  items?: CoverageItem[];
  occurrence_identity?: { removed_representations?: number; reconciled_occurrences?: number };
  reference_identity_summary?: { unverified_semantic_mapping_count?: number };
  relation_reconciliation?: { duplicate_source_row_count?: number; distinct_fact_count?: number };
  relation_representation_counts?: Record<string, number>;
  source_reference_o2o_summary?: { counts?: Record<string, number> };
  o2o_inventory_summary?: {
    returned_candidate_count?: number; truncated_candidate_count?: number;
    complete?: boolean; deferred_sources?: unknown[];
  };
}

const LABELS: Record<string, string> = {
  table: "Source tables", reference: "Reference families", event: "Timestamp candidates",
  relation: "Relationship candidates", attribute: "Attribute/value candidates",
};

const REPRESENTATIONS = {
  direct_o2o: "Direct object-to-object mapping (O2O)",
  represented_via_events: "Represented through event-object associations; no direct O2O mapping",
  unresolved: "No relationship mapping recorded",
};

function sourceLabel(item: CoverageItem) {
  if (item.inventory_kind === "json_family_pair" && item.source_table
    && item.source_columns?.length && item.source_prefix && item.target_prefix) {
    return `${item.source_table}.${item.source_columns[0]} ${item.array_path ?? "$"}: `
      + `${item.source_prefix} → ${item.target_prefix} (same source row)`;
  }
  if (item.kind === "relation" && item.source_table && item.target_table
    && item.source_columns?.length && item.target_columns?.length) {
    return `${item.source_columns.map((column) => `${item.source_table}.${column}`).join(", ")} → ${
      item.target_columns.map((column) => `${item.target_table}.${column}`).join(", ")}`;
  }
  return item.source ?? item.item_id;
}

export function SourceCoverageSummary({ value }: { value: unknown }) {
  const [visibleCount, setVisibleCount] = useState(25);
  const [showMapped, setShowMapped] = useState(false);
  const [kindFilter, setKindFilter] = useState("all");
  const report = value as CoverageReport | null;
  if (!report?.items?.length) return null;
  const unresolved = report.items.filter((item) => item.status === "unresolved").length;
  const bindingSources = report.items.filter((item) => item.kind === "table" && item.usage_basis === "value_binding").length;
  const relationSources = report.items.filter((item) => item.kind === "table" && item.usage_basis === "object_reference_source").length;
  const items = report.items.filter((item) => (showMapped || item.status !== "mapped")
    && (kindFilter === "all" || item.kind === kindFilter));
  const relationCounts = report.relation_representation_counts;
  return (
    <section className="panel" aria-label="Source coverage">
      <h4>Source coverage</h4>
      <p>{unresolved ? `${unresolved} source items remain unresolved: this export is partial.`
        : "All recorded source candidates have a mapping or an explicit exclusion."}</p>
      <p className="muted">
        Scope: {report.scope_tables?.join(", ") || "selected sources"}.
        These are mapping decisions, not event counts or accuracy against ground truth.
        Excluded items are not extracted; mapped items still need semantic review.
      </p>
      {bindingSources ? <p>{bindingSources} sources supply clock, label or attribute values through lookups/expressions.
        This use does not imply new object or event types, or complete source-row extraction.</p> : null}
      {relationSources ? <p>{relationSources} explicit relation sources supply O2O endpoints.
        This use does not imply new objects/events, complete source-row extraction or verified business meaning.</p> : null}
      {report.reference_identity_summary?.unverified_semantic_mapping_count ? <p>
        {report.reference_identity_summary.unverified_semantic_mapping_count} reference object mappings
        preserve observed literal identities; their business meaning still needs review.
        These counts refer to mappings, not object instances or verified business concepts.
      </p> : null}
      {report.occurrence_identity?.removed_representations ? <p>
        Occurrence reconciliation: {report.occurrence_identity.removed_representations} duplicate representations
        consolidated into {report.occurrence_identity.reconciled_occurrences} evidenced occurrences.
        Additional object links and source lineage are retained.
      </p> : null}
      {report.relation_reconciliation?.duplicate_source_row_count ? <p>
        Object relations: {report.relation_reconciliation.duplicate_source_row_count} repeated source rows
        reconciled; {report.relation_reconciliation.distinct_fact_count} distinct directed, qualified facts retained.
        Raw occurrences remain in the saved materialization and lineage audit; this is not event deduplication.
      </p> : null}
      {relationCounts ? <p>
        Relationship candidates: {relationCounts.direct_o2o ?? 0} direct O2O mappings;
        {" "}{relationCounts.represented_via_events ?? 0} represented through events;
        {" "}{relationCounts.unresolved ?? 0} without a mapping.
        These count source candidates, not exported relation instances or newly discovered facts.
      </p> : null}
      {report.o2o_inventory_summary ? <p>
        Independent O2O review: {report.o2o_inventory_summary.returned_candidate_count ?? 0} source candidates.
        {report.o2o_inventory_summary.truncated_candidate_count
          ? ` ${report.o2o_inventory_summary.truncated_candidate_count} additional candidates exceed the review cap.` : ""}
        {report.o2o_inventory_summary.deferred_sources?.length
          ? ` ${report.o2o_inventory_summary.deferred_sources.length} source observations still need interpretation.` : ""}
        {" "}This inventory is independent of the generated blueprint. Samples and accounted items do not prove complete or correct business relationships.
      </p> : null}
      {report.source_reference_o2o_summary?.counts && Object.keys(report.source_reference_o2o_summary.counts).length > 0 ? <p>
        Source-reference controller: {Object.entries(report.source_reference_o2o_summary.counts)
          .map(([name, count]) => `${name.replace(/_/g, " ")}: ${count}`).join("; ")}.
        These are candidate decisions, not semantic accuracy or event counts.
      </p> : null}
      <table>
        <thead><tr><th>Source candidates</th><th>Mapped</th><th>Excluded</th><th>Unresolved</th></tr></thead>
        <tbody>{Object.entries(report.counts ?? {}).map(([kind, counts]) => (
          <tr key={kind}><th scope="row">{LABELS[kind] ?? kind}</th>
            <td>{counts.mapped ?? 0}</td><td>{counts.excluded ?? 0}</td><td>{counts.unresolved ?? 0}</td>
          </tr>
        ))}</tbody>
      </table>
      <details>
        <summary>Inspect decisions and remaining work ({report.items.length} recorded items)</summary>
        <label>Candidate kind <select aria-label="Filter source candidates" value={kindFilter}
          onChange={(event) => { setKindFilter(event.target.value); setVisibleCount(25); }}>
          <option value="all">All candidates</option>
          {Object.entries(LABELS).map(([kind, label]) => <option key={kind} value={kind}>{label}</option>)}
        </select></label>
        <label><input type="checkbox" checked={showMapped} onChange={(event) => {
          setShowMapped(event.target.checked); setVisibleCount(25);
        }} /> Include mapped items</label>
        <ul>{items.slice(0, visibleCount).map((item) => (
          <li key={item.item_id}><strong>{sourceLabel(item)}</strong>: {item.status}
            {item.rationale ? ` — ${item.rationale}` : ""}
            {item.kind === "relation" && item.basis ? <span> · Source: {item.basis.replace(/_/g, " ")}</span> : null}
            {item.kind === "relation" && item.representation ? <span> · {REPRESENTATIONS[item.representation]}</span> : null}
            {item.inventory_kind === "json_family_pair"
              ? <span> · Observed association candidate; business role and direction need independent evidence.</span> : null}
            {item.representation === "direct_o2o" && item.representation_kinds?.includes("represented_via_events")
              ? <span> · Also represented through events; this is not an additional discovered fact.</span> : null}
            {item.needs_association_decision ? <span> · Object references do not require their own event clock; an association decision remains open.</span> : null}
            {item.usage_basis === "value_binding" ? " · Used by a value lookup/expression; this does not imply a new object or event type." : ""}
            {item.value_binding_roles?.includes("activity") ? " · Value used as an activity label." : ""}
            {item.value_binding_roles?.includes("object_reference") ? " · Value used as an O2O endpoint; not a separately exported attribute." : ""}
            {item.needs_focused_identity_probe ? " · A rare-family probe is pending; one sampled ID does not establish source rarity." : ""}
            {item.identity_observation?.focused_probe_completed ? ` · Focused bounded sample: ${item.identity_observation.distinct_sample_id_count ?? 0} distinct IDs; source cardinality and business meaning remain unverified.` : ""}
            <br /><code>{item.item_id}</code>
            {item.evidence_references?.length ? <span> · Evidence: {item.evidence_references.join(", ")}</span> : null}
          </li>
        ))}</ul>
        {visibleCount < items.length ? <button type="button" onClick={() => setVisibleCount((count) => count + 25)}>
          Show 25 more ({items.length - visibleCount} remaining)
        </button> : null}
        {!items.length ? <p>No excluded or unresolved items.</p> : null}
      </details>
    </section>
  );
}
