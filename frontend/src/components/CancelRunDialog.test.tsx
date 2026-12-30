import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

import { CancelRunDialog } from "./CancelRunDialog";

describe("CancelRunDialog", () => {
  it("requires explicit confirmation and explains cooperative cancellation", () => {
    const markup = renderToStaticMarkup(
      <CancelRunDialog
        error={null}
        isCancelling={false}
        onCancel={vi.fn()}
        onClose={vi.fn()}
        run={{
          run_id: "run-active",
          current_step: "agent_3_blueprint",
        }}
      />
    );

    expect(markup).toContain("Cancel workflow run?");
    expect(markup).toContain("provider request that is already in flight");
    expect(markup).toContain("Keep running");
    expect(markup).toContain("Yes, cancel run");
    expect(markup).toContain("agent_3_blueprint");
  });
});
