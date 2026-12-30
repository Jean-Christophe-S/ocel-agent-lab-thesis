import type {
  DatasetMetadata,
  DatasetSummary,
  SchemaContext,
  LLMStatus,
  LLMModelCatalog,
  LLMProviderErrorPayload,
  WorkflowProcessSelectionRequest,
  WorkflowDefaults,
  WorkflowRunDeleteResponse,
  WorkflowRunRequest,
  WorkflowRunState,
  WorkflowRunPage,
  WorkflowRunStatus,
  WorkflowRunSummary,
  WorkflowArtifactContent,
  EvidenceOverviewResponse,
  EvidenceRoundDetailResponse,
  WorkflowRunUpdateRequest,
} from "./types";

const configuredBaseUrl = import.meta.env.VITE_API_BASE_URL?.replace(/\/$/, "") ?? "";

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly providerError?: LLMProviderErrorPayload
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function fetchJson<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${configuredBaseUrl}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...options?.headers,
    },
    ...options,
  });

  if (!response.ok) {
    // Backend provider errors may be returned as structured detail objects; surface
    // the human-readable message instead of a generic HTTP status.
    let message = `${response.status} ${response.statusText}`;
    let providerError: LLMProviderErrorPayload | undefined;
    try {
      const payload = (await response.json()) as {
        detail?: string | { message?: string } | LLMProviderErrorPayload;
      };
      if (typeof payload.detail === "string") {
        message = payload.detail;
      } else if (isLLMProviderErrorPayload(payload.detail)) {
        providerError = payload.detail;
        message = formatProviderError(payload.detail);
      } else if (hasMessage(payload.detail)) {
        message = payload.detail.message;
      }
    } catch {
      // Keep the HTTP status message when the backend does not return JSON.
    }
    throw new ApiError(message, response.status, providerError);
  }

  return (await response.json()) as T;
}

function isLLMProviderErrorPayload(
  value: unknown
): value is LLMProviderErrorPayload {
  return (
    Boolean(value) &&
    typeof value === "object" &&
    !Array.isArray(value) &&
    (value as { type?: unknown }).type === "llm_provider_error" &&
    typeof (value as { user_message?: unknown }).user_message === "string"
  );
}

function hasMessage(value: unknown): value is { message: string } {
  return (
    Boolean(value) &&
    typeof value === "object" &&
    !Array.isArray(value) &&
    typeof (value as { message?: unknown }).message === "string"
  );
}

function formatProviderError(error: LLMProviderErrorPayload): string {
  const details = [
    `Provider: ${error.provider}`,
    error.model ? `Model: ${error.model}` : null,
    `Category: ${error.category}`,
    error.status_code ? `Status: ${error.status_code}` : null,
    `Retryable: ${error.retryable ? "yes" : "no"}`,
    typeof error.attempt_count === "number"
      ? `Attempts: ${error.attempt_count}${
          typeof error.max_attempts === "number" ? `/${error.max_attempts}` : ""
        }`
      : null,
    typeof error.request_timeout_seconds === "number"
      ? `Request timeout: ${error.request_timeout_seconds}s`
      : null,
    typeof error.elapsed_seconds === "number"
      ? `Elapsed: ${error.elapsed_seconds}s`
      : null,
    error.timeout_kind ? `Timeout kind: ${error.timeout_kind}` : null,
  ].filter(Boolean);

  return `${error.user_message}\n${details.join(" | ")}`;
}

export function getApiBaseUrl(): string {
  return configuredBaseUrl || "Vite proxy";
}

export function getHealth(): Promise<{ status: string }> {
  return fetchJson<{ status: string }>("/health");
}

export function getLLMStatus(): Promise<LLMStatus> {
  return fetchJson<LLMStatus>("/llm/status");
}

export function getLLMModels(
  provider: string,
  refresh = false
): Promise<LLMModelCatalog> {
  const query = new URLSearchParams({ provider });
  if (refresh) {
    query.set("refresh", "true");
  }
  return fetchJson<LLMModelCatalog>(`/llm/models?${query.toString()}`);
}

export function getWorkflowDefaults(): Promise<WorkflowDefaults> {
  return fetchJson<WorkflowDefaults>("/workflow/defaults");
}

export function listDatasets(): Promise<DatasetSummary[]> {
  return fetchJson<DatasetSummary[]>("/datasets");
}

export function getDataset(datasetId: string): Promise<DatasetMetadata> {
  return fetchJson<DatasetMetadata>(`/datasets/${encodeURIComponent(datasetId)}`);
}

export function getDatasetSchema(datasetId: string): Promise<SchemaContext> {
  return fetchJson<SchemaContext>(
    `/datasets/${encodeURIComponent(datasetId)}/schema`
  );
}

export async function createWorkflowRun(
  request: WorkflowRunRequest
): Promise<WorkflowRunState> {
  const job = await fetchJson<WorkflowJob>("/workflow/jobs", {
    method: "POST",
    body: JSON.stringify({ ...request, enable_review_pause: true }),
  });
  return waitForWorkflowJob(job);
}

export interface WorkflowJob {
  job_id: string;
  run_id: string;
  status: "queued" | "running" | "finished" | "failed" | "interrupted";
  error?: string;
}

export async function waitForWorkflowJob(initial: WorkflowJob): Promise<WorkflowRunState> {
  let job = initial;
  while (job.status === "queued" || job.status === "running") {
    await new Promise((resolve) => window.setTimeout(resolve, 1000));
    job = await fetchJson<WorkflowJob>(`/workflow/jobs/${job.job_id}`);
  }
  if (job.status !== "finished") {
    throw new Error(job.error ?? "Workflow job stopped; inspect the saved run.");
  }
  return getWorkflowRun(job.run_id);
}

export interface ReviewProposal {
  proposal_id: string;
  explanation: string;
  plan: { operations: unknown[] };
}

export function getRecoveryStatus(runId: string): Promise<{ available: boolean; interrupted: boolean }> {
  return fetchJson(`/workflow/runs/${encodeURIComponent(runId)}/recovery-status`);
}

export function proposeReview(runId: string, feedback: string): Promise<ReviewProposal> {
  return fetchJson(`/workflow/runs/${encodeURIComponent(runId)}/review-proposal`, {
    method: "POST", body: JSON.stringify({ feedback }),
  });
}

export async function recoverWorkflowRun(runId: string, proposalId?: string, autoDiagnose = false, feedback = ""): Promise<WorkflowJob> {
  return fetchJson<WorkflowJob>(`/workflow/runs/${encodeURIComponent(runId)}/recover`, {
    method: "POST", body: JSON.stringify({ acknowledge_new_attempt: true, proposal_id: proposalId, auto_diagnose: autoDiagnose, feedback }),
  });
}

export function getWorkflowRun(runId: string): Promise<WorkflowRunState> {
  return fetchJson<WorkflowRunState>(
    `/workflow/runs/${encodeURIComponent(runId)}?include_artifacts=false`
  );
}

export function listWorkflowRuns(): Promise<WorkflowRunSummary[]> {
  return fetchJson<WorkflowRunSummary[]>("/workflow/runs");
}

export function listWorkflowRunPage(
  page: number,
  pageSize: number
): Promise<WorkflowRunPage> {
  const query = new URLSearchParams({
    page: String(page),
    page_size: String(pageSize),
  });
  return fetchJson<WorkflowRunPage>(`/workflow/runs/page?${query.toString()}`);
}

export function getWorkflowRunStatus(
  runId: string,
  signal?: AbortSignal
): Promise<WorkflowRunStatus> {
  return fetchJson<WorkflowRunStatus>(
    `/workflow/runs/${encodeURIComponent(runId)}/status`,
    { signal }
  );
}

export function getWorkflowRunArtifact(
  runId: string,
  artifactId: string,
  signal?: AbortSignal
): Promise<WorkflowArtifactContent> {
  return fetchJson<WorkflowArtifactContent>(
    `/workflow/runs/${encodeURIComponent(runId)}/artifacts/${encodeURIComponent(
      artifactId
    )}`,
    { signal }
  );
}

export function getWorkflowRunEvidence(
  runId: string
): Promise<EvidenceOverviewResponse> {
  return fetchJson<EvidenceOverviewResponse>(
    `/workflow/runs/${encodeURIComponent(runId)}/evidence`
  );
}

export function getWorkflowRunEvidenceRound(
  runId: string,
  stage: "agent_1" | "agent_3",
  roundId: string
): Promise<EvidenceRoundDetailResponse> {
  return fetchJson<EvidenceRoundDetailResponse>(
    `/workflow/runs/${encodeURIComponent(runId)}/evidence/${encodeURIComponent(
      stage
    )}/${encodeURIComponent(roundId)}`
  );
}

export async function fetchWorkflowRunArtifactsZip(
  runId: string
): Promise<{ blob: Blob; filename: string }> {
  const response = await fetch(
    `${configuredBaseUrl}/workflow/runs/${encodeURIComponent(runId)}/download`
  );

  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload.detail) {
        message = payload.detail;
      }
    } catch {
      // Keep the HTTP status message when the backend does not return JSON.
    }
    throw new ApiError(message, response.status);
  }

  return {
    blob: await response.blob(),
    filename:
      filenameFromContentDisposition(response.headers.get("Content-Disposition")) ??
      `${runId}.zip`,
  };
}

export function selectWorkflowProcess(
  runId: string,
  request: WorkflowProcessSelectionRequest
): Promise<WorkflowRunState> {
  return fetchJson<WorkflowRunState>(
    `/workflow/runs/${encodeURIComponent(
      runId
    )}/select-process?include_artifacts=false`,
    {
      method: "POST",
      body: JSON.stringify(request),
    }
  );
}

export function updateWorkflowRun(
  runId: string,
  request: WorkflowRunUpdateRequest
): Promise<WorkflowRunState> {
  return fetchJson<WorkflowRunState>(
    `/workflow/runs/${encodeURIComponent(runId)}?include_artifacts=false`,
    {
      method: "PATCH",
      body: JSON.stringify(request),
    }
  );
}

export function deleteWorkflowRun(
  runId: string
): Promise<WorkflowRunDeleteResponse> {
  return fetchJson<WorkflowRunDeleteResponse>(
    `/workflow/runs/${encodeURIComponent(runId)}`,
    {
      method: "DELETE",
    }
  );
}

export function cancelWorkflowRun(runId: string): Promise<WorkflowRunState> {
  return fetchJson<WorkflowRunState>(
    `/workflow/runs/${encodeURIComponent(runId)}/cancel?include_artifacts=false`,
    {
      method: "POST",
    }
  );
}

function filenameFromContentDisposition(header: string | null): string | null {
  if (!header) {
    return null;
  }

  const utf8Match = header.match(/filename\*=UTF-8''([^;]+)/i);
  if (utf8Match?.[1]) {
    try {
      return decodeURIComponent(utf8Match[1]);
    } catch {
      return utf8Match[1];
    }
  }

  const filenameMatch = header.match(/filename="?([^";]+)"?/i);
  return filenameMatch?.[1] ?? null;
}
