import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { RunRecoveryPanel } from "./RunRecoveryPanel";

import {
  cancelWorkflowRun,
  createWorkflowRun,
  deleteWorkflowRun,
  getWorkflowDefaults,
  getWorkflowRun,
  getWorkflowRunStatus,
  listWorkflowRunPage,
  selectWorkflowProcess,
  updateWorkflowRun,
  waitForWorkflowJob,
  type WorkflowJob,
} from "../api";
import type {
  DatasetSummary,
  WorkflowDefaults,
  WorkflowRunState,
  WorkflowRunStatus,
  WorkflowRunSummary,
} from "../types";
import { useLLMSessionSettings } from "../llmSessionSettings";
import { loadWorkflowRunDraft, saveWorkflowRunDraft } from "../workflowRunDraftStorage";
import {
  buildWorkflowRunRequest,
  createDraftFromDefaults,
  duplicateConfigurationFromRun,
  FALLBACK_WORKFLOW_DEFAULTS,
  getConfigurationBlockers,
  getRunAgentConfigValue,
  getRunSampleLimit,
  type WorkflowRunDraft,
} from "../workflowRunConfiguration";
import {
  formatWorkflowFailure,
  isManualProcessSelectionPending,
  needsWorkflowRunHydration,
  shouldAcceptWorkflowRunUpdate,
  shouldPollWorkflowRun,
} from "../workflowRunState";
import { ArtifactInspector } from "./ArtifactInspector";
import { CandidateProcessPanel } from "./CandidateProcessPanel";
import {
  CancelRunDialog,
  type CancelRunTarget,
} from "./CancelRunDialog";
import { DeleteRunDialog } from "./DeleteRunDialog";
import { EvidenceRoundsPanel } from "./EvidenceRoundsPanel";
import { RenameRunDialog } from "./RenameRunDialog";
import { RunList } from "./RunList";
import { WorkflowExecutionOverlay } from "./WorkflowExecutionOverlay";
import { WorkflowRunConfiguration } from "./WorkflowRunConfiguration";
import { WorkflowStepper } from "./WorkflowStepper";

interface WorkflowDashboardProps {
  datasets: DatasetSummary[];
  selectedDatasetId: string;
  selectedRun: WorkflowRunState | null;
  onSelectDataset: (datasetId: string) => void;
  onSelectRun: (run: WorkflowRunState | null) => void;
  onOpenSettings: () => void;
}

export function WorkflowDashboard({
  datasets,
  onSelectDataset,
  onSelectRun,
  onOpenSettings,
  selectedDatasetId,
  selectedRun,
}: WorkflowDashboardProps) {
  const {
    agent1Model,
    agent1Provider,
    agent3Model,
    agent3Provider,
    externalLlmEnabled,
    setAgent1Model,
    setAgent1Provider,
    setAgent3Model,
    setAgent3Provider,
    status: llmStatus,
    statusError: llmStatusError,
  } = useLLMSessionSettings();
  const [workflowDefaults, setWorkflowDefaults] = useState<WorkflowDefaults>(
    FALLBACK_WORKFLOW_DEFAULTS
  );
  const [defaultsLoading, setDefaultsLoading] = useState(true);
  const [defaultsWarning, setDefaultsWarning] = useState<string | null>(null);
  const [draftInitialized, setDraftInitialized] = useState(false);
  const [cachedDraft] = useState(loadWorkflowRunDraft);
  const [draft, setDraft] = useState<WorkflowRunDraft>(() => ({
    ...createDraftFromDefaults(
      FALLBACK_WORKFLOW_DEFAULTS,
      selectedDatasetId || FALLBACK_WORKFLOW_DEFAULTS.dataset_id
    ),
    ...cachedDraft,
  }));
  const [duplicateStatus, setDuplicateStatus] = useState<string | null>(null);
  const [selectedCandidateId, setSelectedCandidateId] = useState("");
  const [runs, setRuns] = useState<WorkflowRunSummary[]>([]);
  const [runPage, setRunPage] = useState(1);
  const [runPageSize, setRunPageSize] = useState(5);
  const [runTotalItems, setRunTotalItems] = useState(0);
  const [runTotalPages, setRunTotalPages] = useState(0);
  const [loadingRuns, setLoadingRuns] = useState(false);
  const [creatingRun, setCreatingRun] = useState(false);
  const [continuingRun, setContinuingRun] = useState(false);
  const [recoveringRun, setRecoveringRun] = useState(false);
  const [updatingRunId, setUpdatingRunId] = useState<string | null>(null);
  const [renameRun, setRenameRun] = useState<WorkflowRunSummary | null>(null);
  const [deleteRun, setDeleteRun] = useState<WorkflowRunSummary | null>(null);
  const [cancelRun, setCancelRun] = useState<CancelRunTarget | null>(null);
  const [renameError, setRenameError] = useState<string | null>(null);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [cancelError, setCancelError] = useState<string | null>(null);
  const [cancellingRunId, setCancellingRunId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [executionPhase, setExecutionPhase] = useState<
    "start" | "continue" | null
  >(null);
  const [executionRunId, setExecutionRunId] = useState<string | null>(null);
  const [backgroundRunId, setBackgroundRunId] = useState<string | null>(null);
  useEffect(() => {
    if (selectedRun?.status !== "running") setBackgroundRunId(null);
  }, [selectedRun?.status]);
  const continuingRunRef = useRef(false);
  const selectedRunRef = useRef(selectedRun);

  const isWaitingForProcessSelection = isManualProcessSelectionPending(selectedRun);
  const selectionReviewRequired = Boolean(
    selectedRun?.selection_review_required
  );
  const pollingRunId =
    executionRunId ??
    (selectedRun?.status === "running" ? selectedRun.run_id : null);
  const selectedRunCandidates = useMemo(
    () => selectedRun?.process_candidates?.candidates ?? [],
    [selectedRun]
  );

  const closeRunDialogs = useCallback(() => {
    setRenameRun(null);
    setDeleteRun(null);
    setCancelRun(null);
    setRenameError(null);
    setDeleteError(null);
    setCancelError(null);
  }, []);

  const acceptRunState = useCallback(
    (run: WorkflowRunState, force = false) => {
      if (
        !force &&
        !shouldAcceptWorkflowRunUpdate(selectedRunRef.current, run)
      ) {
        return false;
      }
      selectedRunRef.current = run;
      onSelectRun(run);
      return true;
    },
    [onSelectRun]
  );

  useEffect(() => {
    selectedRunRef.current = selectedRun;
  }, [selectedRun]);

  const refreshRuns = useCallback(() => {
    closeRunDialogs();
    setLoadingRuns(true);
    setError(null);

    listWorkflowRunPage(runPage, runPageSize)
      .then((result) => {
        setRuns(result.items);
        setRunTotalItems(result.total_items);
        setRunTotalPages(result.total_pages);
        if (result.page !== runPage) {
          setRunPage(result.page);
        }
      })
      .catch((caughtError: unknown) => {
        setError(
          caughtError instanceof Error
            ? caughtError.message
            : "Failed to load workflow runs"
        );
      })
      .finally(() => {
        setLoadingRuns(false);
      });
  }, [closeRunDialogs, runPage, runPageSize]);

  useEffect(() => {
    refreshRuns();
  }, [refreshRuns]);

  useEffect(() => {
    let cancelled = false;

    getWorkflowDefaults()
      .then((defaults) => {
        if (!cancelled) {
          setWorkflowDefaults(defaults);
          setDefaultsWarning(null);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setWorkflowDefaults(FALLBACK_WORKFLOW_DEFAULTS);
          setDefaultsWarning(
            "Workflow defaults could not be loaded. Safe documented fallback " +
              "values are shown; they may differ from the running backend."
          );
        }
      })
      .finally(() => {
        if (!cancelled) {
          setDefaultsLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (defaultsLoading || draftInitialized || datasets.length === 0) {
      return;
    }
    const savedDatasetAvailable = datasets.some(
      (dataset) => dataset.id === cachedDraft?.datasetId && dataset.availability.available
    );
    const defaultDatasetId = savedDatasetAvailable
      ? cachedDraft!.datasetId!
      : resolveDefaultDatasetId(workflowDefaults, datasets, selectedDatasetId);
    setDraft({
      ...createDraftFromDefaults(workflowDefaults, defaultDatasetId),
      ...cachedDraft,
      datasetId: defaultDatasetId,
    });
    onSelectDataset(defaultDatasetId);
    setDraftInitialized(true);
  }, [
    datasets,
    cachedDraft,
    defaultsLoading,
    draftInitialized,
    onSelectDataset,
    selectedDatasetId,
    workflowDefaults,
  ]);

  useEffect(() => {
    // Do not overwrite saved settings with fallback values while defaults load.
    if (draftInitialized) saveWorkflowRunDraft(draft);
  }, [draft, draftInitialized]);

  useEffect(() => {
    closeRunDialogs();
    setSelectedCandidateId("");
  }, [closeRunDialogs, selectedRun?.run_id]);

  useEffect(() => {
    if (!isWaitingForProcessSelection) {
      setSelectedCandidateId("");
    }
  }, [isWaitingForProcessSelection]);

  useEffect(() => {
    if (!pollingRunId) {
      return undefined;
    }

    let cancelled = false;
    let timer: number | undefined;
    let controller: AbortController | null = null;
    const poll = async () => {
      controller = new AbortController();
      try {
        const status = await getWorkflowRunStatus(
          pollingRunId,
          controller.signal
        );
        if (cancelled) {
          return;
        }
        const currentRun = selectedRunRef.current;
        let hydratedRun: WorkflowRunState | null = null;
        if (needsWorkflowRunHydration(currentRun, status.run_id)) {
          hydratedRun = await getWorkflowRun(status.run_id).catch(() => null);
          if (cancelled) {
            return;
          }
          if (hydratedRun) {
            acceptRunState(hydratedRun, true);
          }
        } else if (currentRun) {
          acceptRunState(applyRunStatus(currentRun, status));
        }
        setRuns((currentRuns) => {
          const found = currentRuns.some((run) => run.run_id === status.run_id);
          if (!found && hydratedRun) {
            return [summarizeRun(hydratedRun), ...currentRuns];
          }
          return currentRuns.map((run) =>
            run.run_id === status.run_id
              ? {
                  ...run,
                  current_step: status.current_step,
                  status: status.status,
                  updated_at: status.updated_at,
                }
              : run
          );
        });
        if (!shouldPollWorkflowRun(status.status, continuingRunRef.current)) {
          const completedRun = await getWorkflowRun(status.run_id);
          if (!cancelled) {
            acceptRunState(completedRun, true);
            refreshRuns();
          }
          return;
        }
      } catch (error) {
        if (cancelled || (error instanceof DOMException && error.name === "AbortError")) {
          return;
        }
        // Preserve the last authoritative state and retry after the full interval.
      }
      if (!cancelled) {
        timer = window.setTimeout(poll, 2000);
      }
    };
    // A client-generated ID exists before the job has created its run.
    // Existing runs, including resumed ones, already have a status endpoint.
    if (creatingRun) {
      timer = window.setTimeout(poll, 2000);
    } else {
      poll();
    }

    return () => {
      cancelled = true;
      controller?.abort();
      if (timer !== undefined) {
        window.clearTimeout(timer);
      }
    };
  }, [acceptRunState, creatingRun, pollingRunId, refreshRuns]);

  function updateDraft(patch: Partial<WorkflowRunDraft>) {
    setDraft((current) => ({ ...current, ...patch }));
    setDuplicateStatus(null);
    if (patch.datasetId !== undefined) {
      setSelectedCandidateId("");
      onSelectDataset(patch.datasetId);
    }
  }

  function handleResetToDefaults() {
    const datasetId = resolveDefaultDatasetId(
      workflowDefaults,
      datasets,
      selectedDatasetId
    );
    setDraft(createDraftFromDefaults(workflowDefaults, datasetId));
    onSelectDataset(datasetId);
    setDuplicateStatus("New-run settings reset to the current backend defaults.");
  }

  function handleUseSelectedRunSettings() {
    if (!selectedRun) {
      return;
    }
    const availableDatasetIds = datasets
      .filter((dataset) => dataset.availability.available)
      .map((dataset) => dataset.id);
    const fallbackDatasetId = availableDatasetIds.includes(draft.datasetId)
      ? draft.datasetId
      : resolveDefaultDatasetId(workflowDefaults, datasets, selectedDatasetId);
    const duplicated = duplicateConfigurationFromRun(
      selectedRun,
      workflowDefaults,
      availableDatasetIds,
      fallbackDatasetId
    );
    setDraft(duplicated.draft);
    const previousAgent1Model = asString(
      getRunAgentConfigValue(selectedRun, "agent_1", "model")
    );
    const previousAgent3Model = asString(
      getRunAgentConfigValue(selectedRun, "agent_3", "model")
    );
    const previousAgent1Provider = asString(
      getRunAgentConfigValue(selectedRun, "agent_1", "provider")
    );
    const previousAgent3Provider = asString(
      getRunAgentConfigValue(selectedRun, "agent_3", "provider")
    );
    if (previousAgent1Provider) {
      setAgent1Provider(previousAgent1Provider);
    }
    if (previousAgent3Provider) {
      setAgent3Provider(previousAgent3Provider);
    }
    if (previousAgent1Model) {
      setAgent1Model(previousAgent1Model);
    }
    if (previousAgent3Model) {
      setAgent3Model(previousAgent3Model);
    }
    onSelectDataset(duplicated.draft.datasetId);
    setDuplicateStatus(
      duplicated.usedDatasetFallback
        ? "Selected-run settings copied. Its dataset is unavailable, so the current dataset was kept."
        : "Selected-run settings copied. Review them before starting a comparison run."
    );
  }

  function handleCreateRun() {
    const blockers = getConfigurationBlockers(
      draft,
      workflowDefaults,
      llmStatus,
      Boolean(llmStatusError),
      datasets
        .filter((dataset) => dataset.availability.available)
        .map((dataset) => dataset.id),
      externalLlmEnabled,
      { agent1Provider, agent3Provider }
    );
    if (blockers.length > 0) {
      setError(blockers.join("\n"));
      return;
    }

    const runId = createClientRunId();
    const request = {
      ...buildWorkflowRunRequest(draft, workflowDefaults, {
        agent1Provider,
        agent3Provider,
        agent1Model,
        agent3Model,
      }),
      run_id: runId,
    };
    setSelectedCandidateId("");
    setExecutionPhase("start");
    setExecutionRunId(runId);
    setCreatingRun(true);
    setError(null);

    createWorkflowRun(request)
      .then((run) => {
        acceptRunState(run);
        setRuns((currentRuns) => {
          const summary = summarizeRun(run);
          const withoutDuplicate = currentRuns.filter(
            (currentRun) => currentRun.run_id !== run.run_id
          );
          return [summary, ...withoutDuplicate];
        });
        if (runPage === 1) {
          refreshRuns();
        } else {
          setRunPage(1);
        }
      })
      .catch(async (caughtError: unknown) => {
        const authoritativeRun = await getWorkflowRun(runId).catch(() => null);
        if (authoritativeRun) {
          acceptRunState(authoritativeRun, true);
        }
        if (authoritativeRun?.status === "failed") {
          setError(null);
        } else {
          setError(
            caughtError instanceof Error
              ? caughtError.message
              : "Failed to create workflow run"
          );
        }
      })
      .finally(() => {
        setCreatingRun(false);
        setExecutionPhase(null);
        setExecutionRunId(null);
      });
  }

  function handleContinueWorkflow() {
    if (
      !selectedRun ||
      !selectedCandidateId.trim() ||
      continuingRunRef.current ||
      !isManualProcessSelectionPending(selectedRun)
    ) {
      return;
    }

    const runId = selectedRun.run_id;
    const selectedCandidate = selectedRunCandidates.find(
      (candidate) =>
        (candidate.candidate_id ?? candidate.name) === selectedCandidateId
    );
    if (!selectedCandidate) {
      setError("The selected candidate is no longer available for this run.");
      return;
    }
    continuingRunRef.current = true;
    setExecutionPhase("continue");
    setExecutionRunId(runId);
    setContinuingRun(true);
    setError(null);

    selectWorkflowProcess(runId, {
      selected_candidate_id: selectedCandidate.candidate_id ?? undefined,
      selected_process_name: selectedCandidate.name,
    })
      .then(async (acceptedRun) => {
        const run = await getWorkflowRun(acceptedRun.run_id).catch(
          () => acceptedRun
        );
        acceptRunState(run, true);
        setRuns((currentRuns) =>
          currentRuns.map((currentRun) =>
            currentRun.run_id === run.run_id ? summarizeRun(run) : currentRun
          )
        );
        refreshRuns();
      })
      .catch(async (caughtError: unknown) => {
        const authoritativeRun = await getWorkflowRun(runId).catch(() => null);
        if (authoritativeRun) {
          acceptRunState(authoritativeRun, true);
          setRuns((currentRuns) =>
            currentRuns.map((currentRun) =>
              currentRun.run_id === authoritativeRun.run_id
                ? summarizeRun(authoritativeRun)
                : currentRun
            )
          );
        }
        if (authoritativeRun?.status === "failed") {
          setError(null);
        } else {
          setError(
            caughtError instanceof Error
              ? caughtError.message
              : "Failed to continue workflow"
          );
        }
      })
      .finally(() => {
        continuingRunRef.current = false;
        setContinuingRun(false);
        setExecutionPhase(null);
        setExecutionRunId(null);
      });
  }

  async function handleRecoveryStarted(job: WorkflowJob) {
    setExecutionRunId(job.run_id);
    setExecutionPhase("continue");
    setRecoveringRun(true);
    setError(null);
    // Poll the new run immediately, including while its first checkpoint is pending.
    try {
      acceptRunState(await waitForWorkflowJob(job), true);
      refreshRuns();
    } catch (caught) {
      const saved = await getWorkflowRun(job.run_id).catch(() => null);
      if (saved) acceptRunState(saved, true);
      refreshRuns();
      setError(saved?.status === "failed" ? null :
        caught instanceof Error ? caught.message : "Recovery failed");
    } finally {
      setRecoveringRun(false);
      setExecutionPhase(null);
      setExecutionRunId(null);
    }
  }

  function handleSelectRun(runId: string) {
    setSelectedCandidateId("");
    setError(null);
    getWorkflowRun(runId)
      .then((run) => {
        acceptRunState(run, true);
      })
      .catch((caughtError: unknown) => {
        setError(
          caughtError instanceof Error ? caughtError.message : "Failed to load run"
        );
      });
  }

  function handleOpenRenameRun(run: WorkflowRunSummary) {
    setRenameError(null);
    setRenameRun(run);
    setDeleteRun(null);
  }

  function handleOpenDeleteRun(run: WorkflowRunSummary) {
    setDeleteError(null);
    setDeleteRun(run);
    setRenameRun(null);
  }

  function handleOpenCancelRun(run: CancelRunTarget) {
    setCancelError(null);
    setCancelRun(run);
    setDeleteRun(null);
    setRenameRun(null);
  }

  function handleConfirmCancelRun() {
    if (!cancelRun || cancellingRunId) {
      return;
    }

    const runId = cancelRun.run_id;
    setCancellingRunId(runId);
    setCancelError(null);

    cancelWorkflowRun(runId)
      .then((cancelledRun) => {
        if (
          selectedRunRef.current?.run_id === runId ||
          executionRunId === runId
        ) {
          acceptRunState(cancelledRun, true);
        }
        setRuns((currentRuns) =>
          currentRuns.map((currentRun) =>
            currentRun.run_id === runId
              ? summarizeRun(cancelledRun)
              : currentRun
          )
        );
        if (executionRunId === runId) {
          setExecutionPhase(null);
        }
        closeRunDialogs();
        refreshRuns();
      })
      .catch((caughtError: unknown) => {
        setCancelError(
          caughtError instanceof Error
            ? caughtError.message
            : "Could not cancel run. Please try again."
        );
      })
      .finally(() => {
        setCancellingRunId(null);
      });
  }

  function handleSaveRename(displayName: string) {
    if (!renameRun || updatingRunId) {
      return;
    }

    const runToRename = renameRun;
    setUpdatingRunId(runToRename.run_id);
    setRenameError(null);

    updateWorkflowRun(runToRename.run_id, { display_name: displayName })
      .then((updatedRun) => {
        setRuns((currentRuns) =>
          currentRuns.map((currentRun) =>
            currentRun.run_id === updatedRun.run_id
              ? summarizeRun(updatedRun)
              : currentRun
          )
        );
        if (selectedRun?.run_id === updatedRun.run_id) {
          onSelectRun(updatedRun);
        }
        closeRunDialogs();
        refreshRuns();
      })
      .catch((caughtError: unknown) => {
        setRenameError(
          caughtError instanceof Error
            ? caughtError.message
            : "Could not rename run. Please try again."
        );
      })
      .finally(() => {
        setUpdatingRunId(null);
      });
  }

  function handleConfirmDeleteRun() {
    if (!deleteRun || updatingRunId) {
      return;
    }

    const runToDelete = deleteRun;
    setSelectedCandidateId("");
    setUpdatingRunId(runToDelete.run_id);
    setDeleteError(null);

    deleteWorkflowRun(runToDelete.run_id)
      .then(() => {
        const remainingRuns = runs.filter(
          (currentRun) => currentRun.run_id !== runToDelete.run_id
        );
        setRuns(remainingRuns);
        setRunTotalItems((current) => Math.max(0, current - 1));
        closeRunDialogs();

        if (selectedRun?.run_id === runToDelete.run_id) {
          const nextRun = remainingRuns[0];
          if (nextRun) {
            handleSelectRun(nextRun.run_id);
          } else {
            onSelectRun(null);
          }
        }
        if (remainingRuns.length === 0 && runPage > 1) {
          setRunPage((current) => Math.max(1, current - 1));
        } else {
          refreshRuns();
        }
      })
      .catch((caughtError: unknown) => {
        setDeleteError(
          caughtError instanceof Error
            ? caughtError.message
            : "Could not delete run. Please try again."
        );
      })
      .finally(() => {
        setUpdatingRunId(null);
      });
  }

  const isRenaming = Boolean(renameRun && updatingRunId === renameRun.run_id);
  const isDeleting = Boolean(deleteRun && updatingRunId === deleteRun.run_id);
  const overlayRun =
    selectedRun?.run_id === executionRunId || (!executionRunId && selectedRun?.status === "running") ? selectedRun : null;
  const overlayDataset = datasets.find(
    (dataset) =>
      dataset.id === (overlayRun?.dataset_id ?? draft.datasetId)
  );

  return (
    <div className="content-stack">
      <header className="page-header">
        <div>
          <p className="eyebrow">Workflow debugging</p>
          <h2>Workflow run laboratory</h2>
        </div>
        <span className="count-pill">{runs.length} runs</span>
      </header>

      {error ? <p className="error-message">{error}</p> : null}
      {selectedRun?.status === "failed" ? (
        <p className="error-message">{formatWorkflowFailure(selectedRun)}</p>
      ) : null}

      <WorkflowRunConfiguration
        creatingRun={creatingRun}
        datasets={datasets}
        defaults={workflowDefaults}
        defaultsLoading={defaultsLoading}
        defaultsWarning={defaultsWarning}
        draft={draft}
        duplicateStatus={duplicateStatus}
        externalLlmEnabled={externalLlmEnabled}
        agent1Model={agent1Model}
        agent1Provider={agent1Provider}
        agent3Model={agent3Model}
        agent3Provider={agent3Provider}
        llmStatus={llmStatus}
        llmStatusFailed={Boolean(llmStatusError)}
        onChange={updateDraft}
        onOpenSettings={onOpenSettings}
        onReset={handleResetToDefaults}
        onStart={handleCreateRun}
        onUseSelectedRunSettings={handleUseSelectedRunSettings}
        selectedRun={selectedRun}
      />

      <WorkflowStepper run={selectedRun} />
      {selectedRun && <RunRecoveryPanel key={selectedRun.run_id} run={selectedRun}
        onRecoveryStarted={handleRecoveryStarted} />}

      <EvidenceRoundsPanel run={selectedRun} />

      {isWaitingForProcessSelection ? (
        <section className="panel manual-selection-panel">
          <div className="panel-heading">
            <h3>
              {selectionReviewRequired
                ? "Candidate evidence review"
                : "Manual process selection"}
            </h3>
            <span className="muted">
              {selectionReviewRequired
                ? "Automatic selection abstained"
                : "Paused after Agent 1"}
            </span>
          </div>
          <p className="empty-state">
            {selectionReviewRequired
              ? "The selected candidate has insufficient data-grounded scope " +
                "evidence. Agent 3 was not invoked. Review the candidate " +
                "coverage artifact and choose a process explicitly."
              : "Agent 1 has identified candidate processes. Select one " +
                "process to continue the workflow."}
          </p>
          <div className="manual-selection-actions">
            <label>
              Selected process
              <select
                onChange={(event) => setSelectedCandidateId(event.target.value)}
                value={selectedCandidateId}
              >
                <option value="">Select a candidate</option>
                {selectedRunCandidates.map((candidate) => (
                  <option
                    key={candidate.candidate_id ?? candidate.name}
                    value={candidate.candidate_id ?? candidate.name}
                  >
                    {candidate.name}
                  </option>
                ))}
              </select>
            </label>
            <button
              className="primary-button"
              disabled={!selectedCandidateId || continuingRun}
              onClick={handleContinueWorkflow}
              type="button"
            >
              {continuingRun ? "Continuing" : "Continue workflow"}
            </button>
          </div>
        </section>
      ) : null}

      <CandidateProcessPanel
        runId={selectedRun?.run_id ?? null}
        artifactAvailable={Boolean(selectedRun?.output_paths?.process_candidates)}
        inlineCandidates={selectedRun?.process_candidates}
        onSelectCandidate={setSelectedCandidateId}
        selectable={isWaitingForProcessSelection}
        selectedCandidateId={selectedCandidateId}
      />

      <RunList
        loading={loadingRuns}
        onCancelRun={handleOpenCancelRun}
        onDeleteRun={handleOpenDeleteRun}
        onRefresh={refreshRuns}
        onRenameRun={handleOpenRenameRun}
        onSelectRun={handleSelectRun}
        runs={runs}
        page={runPage}
        pageSize={runPageSize}
        totalItems={runTotalItems}
        totalPages={runTotalPages}
        onPageChange={setRunPage}
        onPageSizeChange={(pageSize) => {
          setRunPageSize(pageSize);
          setRunPage(1);
        }}
        selectedRunId={selectedRun?.run_id ?? null}
        updatingRunId={updatingRunId ?? cancellingRunId}
      />

      <ArtifactInspector run={selectedRun} />

      <RenameRunDialog
        error={renameError}
        isSaving={isRenaming}
        onClose={isRenaming ? noop : closeRunDialogs}
        onSave={handleSaveRename}
        run={renameRun}
      />

      <WorkflowExecutionOverlay
        onDismiss={() => setBackgroundRunId(executionRunId ?? selectedRun?.run_id ?? null)}
        cancelling={cancellingRunId === executionRunId}
        dataset={overlayDataset}
        onCancel={() => {
          if (overlayRun) {
            handleOpenCancelRun(overlayRun);
          }
        }}
        open={backgroundRunId !== (executionRunId ?? selectedRun?.run_id) && ((Boolean(executionPhase) && (creatingRun || continuingRun || recoveringRun)) || selectedRun?.status === "running")}
        phase={executionPhase ?? "start"}
        run={overlayRun}
      />

      <DeleteRunDialog
        error={deleteError}
        isDeleting={isDeleting}
        onClose={isDeleting ? noop : closeRunDialogs}
        onDelete={handleConfirmDeleteRun}
        run={deleteRun}
      />

      <CancelRunDialog
        error={cancelError}
        isCancelling={Boolean(
          cancelRun && cancellingRunId === cancelRun.run_id
        )}
        onCancel={handleConfirmCancelRun}
        onClose={closeRunDialogs}
        run={cancelRun}
      />
    </div>
  );
}

function summarizeRun(run: WorkflowRunState): WorkflowRunSummary {
  return {
    run_id: run.run_id,
    dataset_id: run.dataset_id,
    current_step: run.current_step,
    status: run.status,
    created_at: run.created_at,
    updated_at: run.updated_at,
    display_name: run.display_name,
    selected_process_name: run.process_selection?.selected_process_name,
    agent_1_mode: asString(getRunAgentConfigValue(run, "agent_1", "mode")),
    agent_3_mode: asString(getRunAgentConfigValue(run, "agent_3", "mode")),
    manual_process_selection: run.manual_process_selection,
    enable_repair: run.enable_repair,
    max_repair_attempts: run.max_repair_attempts,
    enable_candidate_repair: run.enable_candidate_repair,
    max_candidate_repair_attempts: run.max_candidate_repair_attempts,
    candidate_repair_strategy: run.candidate_repair_strategy,
    blueprint_repair_strategy: run.blueprint_repair_strategy,
    enable_post_sql_repair: run.enable_post_sql_repair,
    max_post_sql_repair_attempts: run.max_post_sql_repair_attempts,
    sample_limit: getRunSampleLimit(run) ?? undefined,
  };
}

function applyRunStatus(
  run: WorkflowRunState,
  status: WorkflowRunStatus
): WorkflowRunState {
  return {
    ...run,
    status: status.status,
    current_step: status.current_step,
    progress: status.progress,
    failure_reason: status.failure_reason,
    failure_details: status.failure_details,
    selection_review_required: status.selection_review_required,
    selection_review_issue_ids: status.selection_review_issue_ids,
    updated_at: status.updated_at,
  };
}

function resolveDefaultDatasetId(
  defaults: WorkflowDefaults,
  datasets: DatasetSummary[],
  currentDatasetId: string
): string {
  const availableDatasets = datasets.filter(
    (dataset) => dataset.availability.available
  );
  if (availableDatasets.some((dataset) => dataset.id === defaults.dataset_id)) {
    return defaults.dataset_id;
  }
  if (availableDatasets.some((dataset) => dataset.id === currentDatasetId)) {
    return currentDatasetId;
  }
  return availableDatasets[0]?.id ?? "";
}

function createClientRunId(): string {
  return `run-${crypto.randomUUID().replace(/-/g, "")}`;
}

function asString(value: string | number | null): string | undefined {
  return typeof value === "string" ? value : undefined;
}

function noop() {
  return undefined;
}
