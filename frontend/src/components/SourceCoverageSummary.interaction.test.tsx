// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SourceCoverageSummary } from "./SourceCoverageSummary";

describe("source relationship coverage filters", () => {
  let container: HTMLDivElement;
  let root: Root;
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
    vi.stubGlobal("fetch", fetchMock);
    container = document.createElement("div");
    document.body.append(container);
    root = createRoot(container);
  });
  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
    vi.resetAllMocks();
  });

  async function filter(value: string) {
    await act(async () => {
      const select = container.querySelector<HTMLSelectElement>("select")!;
      select.value = value;
      select.dispatchEvent(new Event("change", { bubbles: true }));
    });
  }

  it("defaults to all kinds and filters relationships without changing the mapped filter", async () => {
    const value = { items: [
      { item_id: "table:observations", kind: "table", status: "unresolved" },
      { item_id: "attribute:value", kind: "attribute", status: "unresolved" },
      { item_id: "relation:unresolved", kind: "relation", status: "unresolved", representation: "unresolved" },
      { item_id: "relation:mapped", kind: "relation", status: "mapped", representation: "direct_o2o", representation_kinds: ["direct_o2o", "represented_via_events"] },
      { item_id: "relation:via-events", kind: "relation", status: "mapped", representation: "represented_via_events" },
    ] };
    await act(async () => root.render(<SourceCoverageSummary value={value} />));
    expect(container.querySelector<HTMLSelectElement>("select")!.value).toBe("all");
    expect(container.querySelectorAll("li")).toHaveLength(3);
    await filter("relation");
    expect(container.querySelectorAll("li")).toHaveLength(1);
    expect(container.textContent).not.toContain("table:observations");
    await act(async () => container.querySelector<HTMLInputElement>('input[type="checkbox"]')!.click());
    expect(container.querySelectorAll("li")).toHaveLength(3);
    expect(container.textContent).toContain("Direct object-to-object mapping (O2O)");
    expect(container.textContent).toContain("no direct O2O mapping");
    expect(container.textContent).toContain("not an additional discovered fact");
    await filter("all");
    expect(container.querySelectorAll("li")).toHaveLength(5);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("resets pagination after filtering but never discards remaining relations", async () => {
    const items = Array.from({ length: 60 }, (_, index) => ({
      item_id: `item:${index}`, kind: index % 2 ? "relation" : "attribute", status: "unresolved",
    }));
    await act(async () => root.render(<SourceCoverageSummary value={{ items }} />));
    await act(async () => container.querySelector<HTMLButtonElement>("button")!.click());
    expect(container.querySelectorAll("li")).toHaveLength(50);
    await filter("relation");
    expect(container.querySelectorAll("li")).toHaveLength(25);
    expect(container.textContent).toContain("5 remaining");
    await act(async () => container.querySelector<HTMLButtonElement>("button")!.click());
    expect(container.querySelectorAll("li")).toHaveLength(30);
    expect(container.textContent).toContain("item:59");
    expect(fetchMock).not.toHaveBeenCalled();
  });
});
