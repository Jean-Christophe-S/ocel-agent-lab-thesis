import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ActivityPreservationSummary } from "./ActivityPreservationSummary";

describe("Activity preservation explanation", () => {
  it("explains loss and coarse attributes without claiming new graph activities", () => {
    const markup = renderToStaticMarkup(<ActivityPreservationSummary value={{
      counts: { unpreserved: 1, attribute_with_explicit_abstraction: 1 },
      items: [{ source: "observations.action", event_type: "Observed", status: "unpreserved" }],
    }} />);
    expect(markup).toContain("1 source-column mappings lose observed distinctions");
    expect(markup).toContain("they do not add activities to the process graph");
    expect(markup).toContain("Inspect source columns and activity choices");
    expect(markup).toContain("observations.action");
    expect(markup).toContain("activity choice explained");
  });
  it("does not imply old reports were assessed", () => {
    expect(renderToStaticMarkup(<ActivityPreservationSummary value={{}} />)).toBe("");
  });
});
