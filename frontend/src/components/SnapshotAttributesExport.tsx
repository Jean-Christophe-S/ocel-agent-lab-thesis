import { useState } from "react";

import { fetchWorkflowRunArtifactsZip } from "../api";

export function SnapshotAttributesExport({ runId, path }: {
  runId: string;
  path: string;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function downloadBundle() {
    setBusy(true);
    setError(null);
    try {
      const { blob, filename } = await fetchWorkflowRunArtifactsZip(runId);
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = filename;
      document.body.appendChild(link);
      try {
        link.click();
      } finally {
        link.remove();
        URL.revokeObjectURL(url);
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Download failed.");
    } finally {
      setBusy(false);
    }
  }

  return <div className="snapshot-attributes-export">
    <h4>Untimed source snapshot attributes</h4>
    <p>
      These observed values have no established attribute-change time. They remain
      in <code>snapshot_attributes.json</code> and the internal export metadata,
      outside the OCEL SQLite attribute-change history. No change timestamp or
      permanent static value is inferred.
    </p>
    <p className="muted">
      Download the full run bundle to keep this sidecar with the OCEL. Large
      snapshot files are not loaded into this inspector automatically; the file
      may be empty when the run has no untimed snapshots.
    </p>
    <p><code>{path}</code></p>
    <button type="button" disabled={busy} aria-busy={busy} onClick={downloadBundle}>
      {busy ? "Downloading run bundle…" : "Download run bundle including snapshots"}
    </button>
    {error ? <p role="alert">{error}</p> : null}
  </div>;
}
