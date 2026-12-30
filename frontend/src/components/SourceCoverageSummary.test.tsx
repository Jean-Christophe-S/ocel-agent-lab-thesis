import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { SourceCoverageSummary } from "./SourceCoverageSummary";

describe("source coverage explanation", () => {
  it("separates qualified relation facts from repeated source rows and events", () => {
    const markup = renderToStaticMarkup(<SourceCoverageSummary value={{
      relation_reconciliation: { duplicate_source_row_count: 14, distinct_fact_count: 120 },
      items: [{ item_id: "table:records", status: "mapped", kind: "table" }],
    }} />);
    expect(markup).toContain("14 repeated source rows");
    expect(markup).toContain("120 distinct directed, qualified facts");
    expect(markup).toContain("saved materialization and lineage audit");
    expect(markup).toContain("not event deduplication");
  });
  it("explains rare-family sampling without claiming whole-source counts", () => {
    const markup = renderToStaticMarkup(<SourceCoverageSummary value={{ items: [
      { item_id: "reference:rare", kind: "reference", status: "unresolved", needs_focused_identity_probe: true },
      { item_id: "reference:focused", kind: "reference", status: "unresolved", identity_observation: { focused_probe_completed: true, distinct_sample_id_count: 8 } },
    ] }} />);
    expect(markup).toContain("one sampled ID does not establish source rarity");
    expect(markup).toContain("Focused bounded sample: 8 distinct IDs");
    expect(markup).toContain("business meaning remain unverified");
  });
  it("distinguishes partial export and exclusions from accuracy", () => {
    const markup = renderToStaticMarkup(<SourceCoverageSummary value={{
      scope_tables: ["observations"], counts: { reference: { mapped: 3, excluded: 1, unresolved: 2 } },
      items: [
        { item_id: "reference:unresolved", kind: "reference", source: "observations.refs", status: "unresolved", rationale: "Identity needs verification" },
        { item_id: "reference:excluded", kind: "reference", status: "excluded", rationale: "Category, not identity", evidence_references: ["probe:categories"] },
      ],
    }} />);
    expect(markup).toContain("this export is partial");
    expect(markup).toContain("not event counts or accuracy");
    expect(markup).toContain("Category, not identity");
    expect(markup).toContain("probe:categories");
    expect(markup).toContain("Reference families");
  });
  it("pages large ledgers without silently truncating them", () => {
    const items = Array.from({ length: 80 }, (_, index) => ({ item_id: `item:${index}`, kind: "reference", status: "unresolved" }));
    const markup = renderToStaticMarkup(<SourceCoverageSummary value={{ items }} />);
    expect(markup).toContain("80 recorded items");
    expect(markup).toContain("55 remaining");
    expect(markup).toContain("item:24");
    expect(markup).not.toContain("item:25</code>");
  });
  it("supports older reports without coverage data", () => {
    expect(renderToStaticMarkup(<SourceCoverageSummary value={undefined} />)).toBe("");
  });
  it("explains reconciliation without implying dropped associations", () => {
    const markup = renderToStaticMarkup(<SourceCoverageSummary value={{
      occurrence_identity: { removed_representations: 9, reconciled_occurrences: 7 },
      items: [{ item_id: "table:observations", status: "mapped", kind: "table" }],
    }} />);
    expect(markup).toContain("9 duplicate representations");
    expect(markup).toContain("Additional object links and source lineage are retained");
  });
  it("keeps provisional identity semantics visible", () => {
    const markup = renderToStaticMarkup(<SourceCoverageSummary value={{
      reference_identity_summary: { unverified_semantic_mapping_count: 3 },
      items: [{ item_id: "reference:sensor:probe", status: "mapped", kind: "reference" }],
    }} />);
    expect(markup).toContain("business meaning still needs review");
    expect(markup).toContain("not object instances or verified business concepts");
  });
  it("explains lookup usage without claiming new extracted types", () => {
    const markup = renderToStaticMarkup(<SourceCoverageSummary value={{
      items: [
        { item_id: "table:clock", kind: "table", status: "mapped", usage_basis: "value_binding" },
        { item_id: "table:labels", kind: "table", status: "mapped", usage_basis: "value_binding" },
      ],
      counts: { attribute: { mapped: 1 } },
    }} />);
    expect(markup).toContain("2 sources supply clock, label or attribute values");
    expect(markup).toContain("does not imply new object or event types");
    expect(markup).toContain("Attribute/value candidates");
  });
  it("distinguishes direct object mappings from event representations", () => {
    const markup = renderToStaticMarkup(<SourceCoverageSummary value={{
      relation_representation_counts: { direct_o2o: 3, represented_via_events: 2, unresolved: 4 },
      items: [{ item_id: "relation:key", kind: "relation", status: "unresolved",
        source_table: "parts", source_columns: ["frame_id"], target_table: "frames", target_columns: ["id"],
        basis: "declared", representation: "unresolved", needs_association_decision: true }],
    }} />);
    expect(markup).toContain("3 direct O2O mappings");
    expect(markup).toContain("2 represented through events");
    expect(markup).toContain("not exported relation instances or newly discovered facts");
    expect(markup).toContain("parts.frame_id → frames.id");
    expect(markup).toContain("Source: declared");
    expect(markup).toContain("Object references do not require their own event clock");
  });
  it("keeps optional controller counts compact and distinguishes endpoint use", () => {
    const markup = renderToStaticMarkup(<SourceCoverageSummary value={{
      source_reference_o2o_summary: { counts: { considered_key_count: 5, added_mapping_count: 2 } },
      items: [
        { item_id: "table:links", kind: "table", status: "mapped", usage_basis: "object_reference_source" },
        { item_id: "attribute:links.target", kind: "attribute", status: "unresolved", value_binding_roles: ["object_reference"] },
      ],
    }} />);
    expect(markup).toContain("considered key count: 5");
    expect(markup).toContain("not semantic accuracy or event counts");
    expect(markup).toContain("1 explicit relation sources supply O2O endpoints");
    expect(markup).toContain("not a separately exported attribute");
  });
  it("does not reinterpret legacy mapped statuses as direct O2O", () => {
    const markup = renderToStaticMarkup(<SourceCoverageSummary value={{
      counts: { relation: { mapped: 4 } },
      items: [{ item_id: "relation:old", kind: "relation", status: "mapped" }],
    }} />);
    expect(markup).toContain("All candidates");
    expect(markup).not.toContain("direct O2O mappings");
    expect(markup).not.toContain("Source-reference controller");
  });
  it("shows independent prospective O2O work and visible review limits", () => {
    const markup = renderToStaticMarkup(<SourceCoverageSummary value={{
      items: [{ item_id: "relation:new", kind: "relation", status: "unresolved" }],
      o2o_inventory_summary: { returned_candidate_count: 2, truncated_candidate_count: 3,
        complete: false, deferred_sources: [{ reason: "ambiguous" }] },
    }} />);
    expect(markup).toContain("Independent O2O review: 2 source candidates");
    expect(markup).toContain("3 additional candidates exceed the review cap");
    expect(markup).toContain("1 source observations still need interpretation");
    expect(markup).toContain("do not prove complete or correct business relationships");
  });
  it("distinguishes JSON families sharing one column without implying business roles", () => {
    const markup = renderToStaticMarkup(<SourceCoverageSummary value={{ items: [{
      item_id: "relation:json", kind: "relation", status: "unresolved",
      inventory_kind: "json_family_pair", source_table: "observations", source_columns: ["refs"],
      source_prefix: "A-", target_prefix: "B-", array_path: "$.links",
    }] }} />);
    expect(markup).toContain("observations.refs $.links: A- → B- (same source row)");
    expect(markup).toContain("business role and direction need independent evidence");
  });
});
