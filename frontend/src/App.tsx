import { useCallback, useEffect, useState } from "react";

import { getWorkflowRun, listDatasets } from "./api";
import { DatasetExplorer } from "./components/DatasetExplorer";
import { Layout, type ActivePage } from "./components/Layout";
import { MetadataPanel } from "./components/MetadataPanel";
import { SettingsPage } from "./components/SettingsPage";
import { WorkflowDashboard } from "./components/WorkflowDashboard";
import type { DatasetSummary, WorkflowRunState } from "./types";

const SELECTED_RUN_STORAGE_KEY = "ocel-agent-lab:selected-run-id";
const ACTIVE_PAGE_STORAGE_KEY = "ocel-agent-lab:active-page";

function App() {
  const [activePage, setActivePage] = useState<ActivePage>(readStoredActivePage);
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [datasetError, setDatasetError] = useState<string | null>(null);
  const [datasetsLoading, setDatasetsLoading] = useState(true);
  const [selectedDatasetId, setSelectedDatasetId] = useState("mock_order_to_cash");
  const [selectedRun, setSelectedRun] = useState<WorkflowRunState | null>(null);

  const handleSelectRun = useCallback((run: WorkflowRunState | null) => {
    setSelectedRun(run);
    if (run) {
      window.sessionStorage.setItem(SELECTED_RUN_STORAGE_KEY, run.run_id);
    } else {
      window.sessionStorage.removeItem(SELECTED_RUN_STORAGE_KEY);
    }
  }, []);

  const handlePageChange = useCallback((page: ActivePage) => {
    setActivePage(page);
    window.sessionStorage.setItem(ACTIVE_PAGE_STORAGE_KEY, page);
  }, []);

  useEffect(() => {
    let cancelled = false;
    setDatasetsLoading(true);

    listDatasets()
      .then((loadedDatasets) => {
        if (cancelled) {
          return;
        }
        setDatasets(loadedDatasets);
        setDatasetError(null);
        setSelectedDatasetId((currentDatasetId) => {
          const availableDatasets = loadedDatasets.filter(
            (dataset) => dataset.availability.available
          );
          if (
            availableDatasets.some((dataset) => dataset.id === currentDatasetId)
          ) {
            return currentDatasetId;
          }
          return availableDatasets[0]?.id ?? currentDatasetId;
        });
      })
      .catch((caughtError: unknown) => {
        if (!cancelled) {
          setDatasetError(
            caughtError instanceof Error
              ? caughtError.message
              : "Failed to load datasets"
          );
        }
      })
      .finally(() => {
        if (!cancelled) {
          setDatasetsLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const storedRunId = window.sessionStorage.getItem(SELECTED_RUN_STORAGE_KEY);
    if (!storedRunId) {
      return;
    }

    let cancelled = false;
    getWorkflowRun(storedRunId)
      .then((run) => {
        if (!cancelled) {
          setSelectedRun(run);
        }
      })
      .catch(() => {
        if (!cancelled) {
          window.sessionStorage.removeItem(SELECTED_RUN_STORAGE_KEY);
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <Layout
      activePage={activePage}
      metadata={
        <MetadataPanel
          datasets={datasets}
          selectedDatasetId={selectedDatasetId}
          selectedRun={selectedRun}
        />
      }
      onPageChange={handlePageChange}
    >
      {activePage === "datasets" ? (
        <DatasetExplorer
          datasets={datasets}
          error={datasetError}
          loading={datasetsLoading}
          onSelectDataset={setSelectedDatasetId}
          selectedDatasetId={selectedDatasetId}
        />
      ) : null}

      {activePage === "workflow" ? (
        <WorkflowDashboard
          datasets={datasets}
          onSelectDataset={setSelectedDatasetId}
          onSelectRun={handleSelectRun}
          selectedDatasetId={selectedDatasetId}
          selectedRun={selectedRun}
          onOpenSettings={() => handlePageChange("settings")}
        />
      ) : null}

      {activePage === "settings" ? (
        <SettingsPage />
      ) : null}
    </Layout>
  );
}

function readStoredActivePage(): ActivePage {
  const storedPage = window.sessionStorage.getItem(ACTIVE_PAGE_STORAGE_KEY);
  return storedPage === "workflow" ||
    storedPage === "settings"
    ? storedPage
    : "datasets";
}

export default App;
