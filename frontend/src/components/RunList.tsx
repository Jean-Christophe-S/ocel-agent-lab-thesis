import { useMemo, useState } from "react";

import { fetchWorkflowRunArtifactsZip } from "../api";
import type { WorkflowRunSummary } from "../types";

interface RunListProps {
  loading: boolean;
  page: number;
  pageSize: number;
  runs: WorkflowRunSummary[];
  selectedRunId: string | null;
  totalItems: number;
  totalPages: number;
  updatingRunId: string | null;
  onCancelRun: (run: WorkflowRunSummary) => void;
  onDeleteRun: (run: WorkflowRunSummary) => void;
  onPageChange: (page: number) => void;
  onPageSizeChange: (pageSize: number) => void;
  onRefresh: () => void;
  onRenameRun: (run: WorkflowRunSummary) => void;
  onSelectRun: (runId: string) => void;
}

type SortKey =
  | "name"
  | "run_id"
  | "dataset_id"
  | "status"
  | "created_at"
  | "selected_process_name"
  | "agent_1_mode"
  | "agent_3_mode"
  | "repair";

type SortDirection = "asc" | "desc";

interface SortConfig {
  key: SortKey;
  direction: SortDirection;
}

const sortableColumns: Array<{ key: SortKey; label: string }> = [
  { key: "name", label: "Name" },
  { key: "run_id", label: "Run ID" },
  { key: "dataset_id", label: "Dataset" },
  { key: "status", label: "Status" },
  { key: "created_at", label: "Created" },
  { key: "selected_process_name", label: "Process" },
  { key: "agent_1_mode", label: "A1 Mode" },
  { key: "agent_3_mode", label: "A3 Mode" },
  { key: "repair", label: "Repair" },
];

export function RunList({
  loading,
  onCancelRun,
  onDeleteRun,
  onPageChange,
  onPageSizeChange,
  onRefresh,
  onRenameRun,
  onSelectRun,
  page,
  pageSize,
  runs,
  selectedRunId,
  totalItems,
  totalPages,
  updatingRunId,
}: RunListProps) {
  const [sortConfig, setSortConfig] = useState<SortConfig>({
    key: "created_at",
    direction: "desc",
  });
  const [downloadingRunId, setDownloadingRunId] = useState<string | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  const sortedRuns = useMemo(
    () => sortRuns(runs, sortConfig),
    [runs, sortConfig]
  );

  function handleSort(key: SortKey) {
    setSortConfig((currentSort) => {
      if (currentSort.key === key) {
        return {
          key,
          direction: currentSort.direction === "asc" ? "desc" : "asc",
        };
      }
      return { key, direction: "asc" };
    });
  }

  async function handleDownloadRun(run: WorkflowRunSummary) {
    setDownloadingRunId(run.run_id);
    setDownloadError(null);
    try {
      const { blob, filename } = await fetchWorkflowRunArtifactsZip(run.run_id);
      triggerBrowserDownload(blob, filename);
    } catch (error) {
      setDownloadError(
        error instanceof Error
          ? error.message
          : "Failed to download run artifacts."
      );
    } finally {
      setDownloadingRunId(null);
    }
  }

  return (
    <section className="panel run-list-panel">
      <div className="panel-heading">
        <h3>Previous workflow runs</h3>
        <button
          className="link-button"
          disabled={loading}
          onClick={onRefresh}
          type="button"
        >
          Refresh
        </button>
      </div>
      {downloadError ? (
        <p className="run-download-error">{downloadError}</p>
      ) : null}

      {runs.length === 0 ? (
        <p className="empty-state">No workflow runs returned by the backend.</p>
      ) : (
        <>
          <div className="data-table-wrapper run-table-wrapper">
            <table className="data-table run-table">
            <thead>
              <tr>
                {sortableColumns.map((column) => (
                  <th
                    aria-sort={getAriaSort(column.key, sortConfig)}
                    key={column.key}
                    scope="col"
                  >
                    <button
                      className={
                        sortConfig.key === column.key
                          ? "sort-button sorted"
                          : "sort-button"
                      }
                      data-sort-direction={
                        sortConfig.key === column.key ? sortConfig.direction : undefined
                      }
                      onClick={() => handleSort(column.key)}
                      type="button"
                    >
                      <span>{column.label}</span>
                      <span className="sort-indicator" aria-hidden="true">
                        <span className="sort-chevron sort-chevron-up" />
                        <span className="sort-chevron sort-chevron-down" />
                      </span>
                    </button>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {sortedRuns.map((run) => {
                const busy = updatingRunId === run.run_id;
                const downloading = downloadingRunId === run.run_id;
                const displayName = getRunDisplayName(run);
                return (
                  <tr
                    className={run.run_id === selectedRunId ? "selected-row" : ""}
                    key={run.run_id}
                  >
                    <td className="run-name-cell">
                      <div className="run-name-group">
                        <div
                          aria-label={`Actions for ${displayName}`}
                          className="run-action-buttons"
                        >
                          <button
                            aria-label={`Rename ${displayName}`}
                            className="run-icon-button"
                            disabled={busy}
                            onClick={() => onRenameRun(run)}
                            title="Rename run"
                            type="button"
                          >
                            <EditIcon />
                          </button>
                          {isCancellable(run) ? (
                            <button
                              aria-label={`Cancel ${displayName}`}
                              className="run-icon-button run-icon-button-danger"
                              disabled={busy}
                              onClick={() => onCancelRun(run)}
                              title="Cancel running workflow"
                              type="button"
                            >
                              <StopIcon />
                            </button>
                          ) : null}
                          <button
                            aria-label={`Delete ${displayName}`}
                            className="run-icon-button run-icon-button-danger"
                            disabled={busy}
                            onClick={() => onDeleteRun(run)}
                            title="Delete run"
                            type="button"
                          >
                            <TrashIcon />
                          </button>
                          <button
                            aria-busy={downloading}
                            aria-label={`Download artifacts for ${displayName}`}
                            className="run-icon-button run-download-button"
                            disabled={downloading}
                            onClick={() => handleDownloadRun(run)}
                            title="Download run artifacts"
                            type="button"
                          >
                            {downloading ? (
                              <span
                                aria-hidden="true"
                                className="run-download-spinner"
                              />
                            ) : (
                              <DownloadIcon />
                            )}
                          </button>
                        </div>
                        <button
                          className="table-link run-name-link"
                          onClick={() => onSelectRun(run.run_id)}
                          title={displayName}
                          type="button"
                        >
                          {displayName}
                        </button>
                      </div>
                    </td>
                    <td className="run-id-cell" title={run.run_id}>
                      {shortenRunId(run.run_id)}
                    </td>
                    <td>{run.dataset_id}</td>
                    <td>{run.status}</td>
                    <td>{formatDate(run.created_at)}</td>
                    <td>{run.selected_process_name ?? "n/a"}</td>
                    <td>{run.agent_1_mode ?? "n/a"}</td>
                    <td>{run.agent_3_mode ?? "n/a"}</td>
                    <td>{getRepairLabel(run)}</td>
                  </tr>
                );
              })}
            </tbody>
            </table>
          </div>
          <nav className="run-pagination" aria-label="Workflow run pages">
            <div className="run-pagination-summary" aria-live="polite">
              Showing {(page - 1) * pageSize + 1}–
              {Math.min(page * pageSize, totalItems)} of {totalItems} runs · Page {page}
              {" "}of {Math.max(totalPages, 1)}
            </div>
            <div className="run-pagination-actions">
              <label className="run-page-size-control">
                Runs per page
                <select
                  aria-label="Runs per page"
                  onChange={(event) => onPageSizeChange(Number(event.target.value))}
                  value={pageSize}
                >
                  {[5, 10, 25, 50].map((size) => (
                    <option key={size} value={size}>
                      {size}
                    </option>
                  ))}
                </select>
              </label>
              <button
                className="secondary-button"
                disabled={loading || page <= 1}
                onClick={() => onPageChange(1)}
                type="button"
              >
                First
              </button>
              <button
                className="secondary-button"
                disabled={loading || page <= 1}
                onClick={() => onPageChange(page - 1)}
                type="button"
              >
                Previous
              </button>
              <button
                className="secondary-button"
                disabled={loading || totalPages === 0 || page >= totalPages}
                onClick={() => onPageChange(page + 1)}
                type="button"
              >
                Next
              </button>
              <button
                className="secondary-button"
                disabled={loading || totalPages === 0 || page >= totalPages}
                onClick={() => onPageChange(totalPages)}
                type="button"
              >
                Last
              </button>
            </div>
          </nav>
        </>
      )}
    </section>
  );
}

function EditIcon() {
  return (
    <svg
      aria-hidden="true"
      className="run-action-icon"
      fill="none"
      focusable="false"
      stroke="currentColor"
      strokeLinecap="round"
      strokeLinejoin="round"
      strokeWidth="2"
      viewBox="0 0 24 24"
    >
      <path d="M12 20h9" />
      <path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z" />
    </svg>
  );
}

function TrashIcon() {
  return (
    <svg
      aria-hidden="true"
      className="run-action-icon"
      fill="none"
      focusable="false"
      stroke="currentColor"
      strokeLinecap="round"
      strokeLinejoin="round"
      strokeWidth="2"
      viewBox="0 0 24 24"
    >
      <path d="M3 6h18" />
      <path d="M8 6V4h8v2" />
      <path d="M19 6l-1 14H6L5 6" />
      <path d="M10 11v5" />
      <path d="M14 11v5" />
    </svg>
  );
}

function DownloadIcon() {
  return (
    <svg
      aria-hidden="true"
      className="run-action-icon"
      fill="none"
      focusable="false"
      stroke="currentColor"
      strokeLinecap="round"
      strokeLinejoin="round"
      strokeWidth="2"
      viewBox="0 0 24 24"
    >
      <path d="M12 3v11" />
      <path d="m7 9 5 5 5-5" />
      <path d="M5 19h14" />
    </svg>
  );
}

function StopIcon() {
  return (
    <svg
      aria-hidden="true"
      className="run-action-icon"
      fill="currentColor"
      focusable="false"
      viewBox="0 0 24 24"
    >
      <rect height="12" rx="1" width="12" x="6" y="6" />
    </svg>
  );
}

function isCancellable(run: WorkflowRunSummary): boolean {
  return ["pending", "running", "waiting_for_process_selection"].includes(
    run.status
  );
}

function triggerBrowserDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function sortRuns(runs: WorkflowRunSummary[], sortConfig: SortConfig) {
  // Preserve input order for ties so selection highlighting does not jump during
  // refreshes or after renaming a run.
  return runs
    .map((run, index) => ({ index, run }))
    .sort((left, right) => {
      const result =
        sortConfig.key === "created_at"
          ? compareDates(left.run.created_at, right.run.created_at, sortConfig.direction)
          : compareStrings(
              getSortValue(left.run, sortConfig.key),
              getSortValue(right.run, sortConfig.key),
              sortConfig.direction
            );

      return result === 0 ? left.index - right.index : result;
    })
    .map(({ run }) => run);
}

function getSortValue(run: WorkflowRunSummary, key: SortKey): string {
  switch (key) {
    case "name":
      return getRunDisplayName(run);
    case "run_id":
      return run.run_id;
    case "dataset_id":
      return run.dataset_id;
    case "status":
      return run.status;
    case "created_at":
      return run.created_at;
    case "selected_process_name":
      return run.selected_process_name ?? "";
    case "agent_1_mode":
      return run.agent_1_mode ?? "";
    case "agent_3_mode":
      return run.agent_3_mode ?? "";
    case "repair":
      return getRepairLabel(run);
  }
}

function getRepairLabel(run: WorkflowRunSummary): string {
  if (run.enable_repair === undefined) {
    return "n/a";
  }
  if (!run.enable_repair) {
    return "Off";
  }
  return `On · ${run.max_repair_attempts ?? "?"} max`;
}

function compareStrings(
  left: string,
  right: string,
  direction: SortDirection
): number {
  const result = left.localeCompare(right, undefined, {
    sensitivity: "base",
    numeric: true,
  });
  return direction === "asc" ? result : -result;
}

function compareDates(
  left: string,
  right: string,
  direction: SortDirection
): number {
  const leftTime = parseDate(left);
  const rightTime = parseDate(right);

  if (leftTime === null && rightTime === null) {
    return 0;
  }
  // Older imported runs may not have timestamps; keep them after sortable rows.
  if (leftTime === null) {
    return 1;
  }
  if (rightTime === null) {
    return -1;
  }

  return direction === "asc" ? leftTime - rightTime : rightTime - leftTime;
}

function parseDate(value: string): number | null {
  const time = new Date(value).getTime();
  return Number.isNaN(time) ? null : time;
}

function getRunDisplayName(run: WorkflowRunSummary): string {
  return run.display_name?.trim() || run.run_id;
}

function shortenRunId(runId: string): string {
  if (runId.length <= 18) {
    return runId;
  }
  return `${runId.slice(0, 8)}...${runId.slice(-6)}`;
}

function getAriaSort(
  key: SortKey,
  sortConfig: SortConfig
): "ascending" | "descending" | "none" {
  if (sortConfig.key !== key) {
    return "none";
  }
  return sortConfig.direction === "asc" ? "ascending" : "descending";
}

function formatDate(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  return date.toLocaleString();
}
