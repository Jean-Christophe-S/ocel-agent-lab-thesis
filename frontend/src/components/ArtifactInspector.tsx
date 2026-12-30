import { useEffect, useMemo, useState } from "react";

import { getWorkflowRunArtifact } from "../api";
import { ActivityPreservationSummary } from "./ActivityPreservationSummary";
import { SourceCoverageSummary } from "./SourceCoverageSummary";
import { SnapshotAttributesExport } from "./SnapshotAttributesExport";
import type {
  OCELQualityReport,
  RuntimeQualityLayer,
  WorkflowRunState,
} from "../types";

interface ArtifactInspectorProps {
  run: WorkflowRunState | null;
}

interface ArtifactEntry {
  id: string;
  artifactId: string | null;
  label: string;
  localValue?: unknown;
  transform?: (value: unknown) => unknown;
}

interface ArtifactGroup {
  id: string;
  label: string;
  entries: ArtifactEntry[];
}

const CORE_ARTIFACTS: Array<[string, string]> = [
  ["schema_context", "SchemaContext"],
  ["schema_evidence_catalog", "Schema Evidence"],
  ["process_candidates", "ProcessCandidates"],
  ["candidate_coverage_report", "Candidate Coverage"],
  ["process_selection", "ProcessSelection"],
  ["original_selected_process_candidate", "Original Selected Candidate"],
  ["final_selected_process_candidate", "Final Selected Candidate"],
  ["candidate_repair_history", "Candidate Repair History"],
  ["blueprint_coverage_report", "Blueprint Coverage"],
  ["original_extraction_blueprint", "Original Blueprint"],
  ["extraction_blueprint", "Final Blueprint"],
  ["repaired_extraction_blueprint", "Repaired Blueprint"],
  ["sql_generation_result", "SQLGenerationResult"],
  ["sql_execution_results", "SQL Execution Summary"],
  ["validation_report", "ValidationReport"],
  ["ocel_quality_report", "Quality Report"],
  ["semantic_uncertainties_text", "Interpretations & uncertainty"],
  ["repair_history", "Repair History"],
];

export function ArtifactInspector({ run }: ArtifactInspectorProps) {
  const groups = useMemo(
    () => buildArtifactGroups(run?.run_id ?? null, run?.output_paths ?? {}),
    [run?.output_paths, run?.run_id]
  );
  const artifacts = useMemo(
    () => groups.flatMap((group) => group.entries),
    [groups]
  );
  const [activeArtifactId, setActiveArtifactId] = useState("metadata");
  const [loadedValues, setLoadedValues] = useState<Record<string, unknown>>({});
  const [loadingArtifactId, setLoadingArtifactId] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  useEffect(() => {
    setLoadedValues({});
    setLoadError(null);
    setActiveArtifactId(
      artifacts.some((artifact) => artifact.id === "metadata")
        ? "metadata"
        : artifacts[0]?.id ?? ""
    );
  }, [artifacts, run?.run_id]);

  const activeArtifact =
    artifacts.find((artifact) => artifact.id === activeArtifactId) ?? artifacts[0];

  useEffect(() => {
    if (!run || !activeArtifact || activeArtifact.artifactId === null) {
      return;
    }
    if (Object.prototype.hasOwnProperty.call(loadedValues, activeArtifact.id)) {
      return;
    }
    let cancelled = false;
    setLoadingArtifactId(activeArtifact.id);
    setLoadError(null);
    getWorkflowRunArtifact(run.run_id, activeArtifact.artifactId)
      .then((artifact) => {
        if (!cancelled) {
          const value = activeArtifact.transform
            ? activeArtifact.transform(artifact.value)
            : artifact.value;
          setLoadedValues((current) => ({
            ...current,
            [activeArtifact.id]: value,
          }));
        }
      })
      .catch((error: unknown) => {
        if (!cancelled) {
          setLoadError(
            error instanceof Error ? error.message : "Failed to load artifact."
          );
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoadingArtifactId(null);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [activeArtifact, loadedValues, run]);

  const activeValue = activeArtifact
    ? activeArtifact.localValue ?? loadedValues[activeArtifact.id]
    : undefined;
  const neutralJsonRelationCount =
    activeArtifact?.artifactId === "ocel_quality_report"
      ? (activeValue as OCELQualityReport | undefined)?.structural?.neutral_json_o2o_relation_count
      : undefined;

  return (
    <section className="panel artifact-inspector-panel">
      <div className="panel-heading artifact-inspector-heading">
        <h3>Artifact inspectors</h3>
        <span className="muted">Loaded individually on demand</span>
      </div>

      {!run ? (
        <p className="empty-state">Create or select a workflow run to inspect artifacts.</p>
      ) : artifacts.length === 0 ? (
        <p className="empty-state">No persisted artifacts are available for this run.</p>
      ) : (
        <div className="artifact-inspector-shell">
          <div className="artifact-tab-list" role="tablist" aria-label="Workflow artifacts">
            {groups.map((group) => (
              <div className="artifact-tab-group" key={group.id}>
                <span className="artifact-tab-group-label">{group.label}</span>
                <div className="tab-list artifact-tab-buttons">
                  {group.entries.map((artifact) => (
                    <button
                      aria-selected={activeArtifactId === artifact.id}
                      className={
                        activeArtifactId === artifact.id
                          ? "tab-button active"
                          : "tab-button"
                      }
                      key={artifact.id}
                      onClick={() => setActiveArtifactId(artifact.id)}
                      role="tab"
                      type="button"
                    >
                      {artifact.label}
                    </button>
                  ))}
                </div>
              </div>
            ))}
          </div>

          {activeArtifact?.artifactId === "ocel_quality_report" && activeValue !== undefined ? (
            <>
              <SourceCoverageSummary value={(activeValue as OCELQualityReport).semantic_coverage} />
              <ActivityPreservationSummary value={(activeValue as OCELQualityReport).activity_preservation} />
              {typeof neutralJsonRelationCount === "number" &&
                Number.isInteger(neutralJsonRelationCount) && neutralJsonRelationCount >= 0 ? (
                <p className="muted" role="note">
                  <strong>Neutral JSON O2O relations: {neutralJsonRelationCount}.</strong>{" "}
                  These record observed same-row co-reference. They do not establish a
                  verified business direction or predicate, and this count is not a semantic accuracy score.
                </p>
              ) : null}
            </>
          ) : null}
          {activeArtifact?.id === "ocel_snapshot_attributes_json" && run ? (
            <SnapshotAttributesExport
              runId={run.run_id}
              path={run.output_paths.ocel_snapshot_attributes_json}
            />
          ) : <pre className="code-viewer artifact-code-viewer" tabIndex={0}>
            <code>
              {loadError
                ? `Artifact could not be loaded: ${loadError}`
                : loadingArtifactId === activeArtifact?.id
                  ? "Loading artifact…"
                  : activeValue === undefined
                    ? "No artifact available"
                    : formatArtifactValue(activeValue)}
            </code>
          </pre>}
        </div>
      )}
    </section>
  );
}

function buildArtifactGroups(
  runId: string | null,
  paths: Record<string, string>
): ArtifactGroup[] {
  if (!runId) {
    return [];
  }
  const coreEntries: ArtifactEntry[] = CORE_ARTIFACTS.filter(
    ([artifactId]) => artifactId in paths
  ).map(([artifactId, label]) => ({
    id: artifactId,
    artifactId,
    label,
  }));
  if ("ocel_quality_report" in paths) {
    coreEntries.push({
      id: "ocel_quality_levels",
      artifactId: "ocel_quality_report",
      label: "Quality Levels",
      transform: qualityLevelView,
    });
  }
  if ("ocel_snapshot_attributes_json" in paths) {
    coreEntries.push({
      id: "ocel_snapshot_attributes_json",
      artifactId: null,
      label: "Untimed snapshots",
      localValue: paths.ocel_snapshot_attributes_json,
    });
  }
  const traceEntries = Object.keys(paths)
    .filter((artifactId) => artifactId.startsWith("trace_"))
    .sort()
    .map((artifactId) => ({
      id: artifactId,
      artifactId,
      label: traceLabel(artifactId),
    }));
  const groups: ArtifactGroup[] = [];
  if (coreEntries.length) {
    groups.push({ id: "core", label: "Core Artifacts", entries: coreEntries });
  }
  if (traceEntries.length) {
    groups.push({ id: "traces", label: "Agent Traces", entries: traceEntries });
  }
  groups.push({
    id: "debug",
    label: "Debug",
    entries: [
      { id: "metadata", artifactId: "metadata", label: "Metadata" },
      {
        id: "workflow_state",
        artifactId: "workflow_state",
        label: "Compact Workflow State",
      },
      {
        id: "raw_artifact_list",
        artifactId: null,
        label: "Raw artifact list",
        localValue: paths,
      },
    ],
  });
  return groups;
}

function traceLabel(artifactId: string): string {
  return artifactId
    .replace(/^trace_/, "")
    .replace(/_/g, " ")
    .replace(/\b\w/g, (letter: string) => letter.toUpperCase());
}

function qualityLevelView(value: unknown): unknown {
  const report = value as OCELQualityReport | null;
  if (!report?.structural_validity) {
    return value;
  }
  const levels: Array<[string, string, RuntimeQualityLayer]> = [
    ["1", "Structural validity", report.structural_validity],
    ["2", "Schema grounding", report.schema_grounding],
    ["3", "Mapping completeness", report.mapping_completeness],
    ["4", "Semantic plausibility", report.semantic_plausibility],
    ["5", "Ambiguity and uncertainty", report.ambiguity_and_uncertainty],
  ];
  return {
    levels: Object.fromEntries(
      levels.map(([number, label, level]) => [
        `${number}. ${label}`,
        {
          status: level.status,
          highest_severity: level.highest_severity,
          issue_count: level.issue_count,
          interpretation: level.interpretation,
          limitations: level.limitations,
          metrics: level.metrics,
        },
      ])
    ),
    issue_counts: report.issue_counts,
    repair_effects: report.repair_effects,
    semantic_coverage: report.semantic_coverage,
    activity_preservation: report.activity_preservation,
    temporal_diagnostics: report.temporal_diagnostics,
    unassessed_dimensions: report.unassessed_dimensions,
    interpretation_limits: report.interpretation_limits,
  };
}

function formatArtifactValue(value: unknown): string {
  return typeof value === "string" ? value : JSON.stringify(value, null, 2);
}
