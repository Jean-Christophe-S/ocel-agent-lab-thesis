import { useEffect, useMemo, useState } from "react";

import { getDataset, getDatasetSchema } from "../api";
import type {
  DatasetMetadata,
  DatasetSummary,
  ForeignKeyInfo,
  SchemaContext,
  TableInfo,
} from "../types";

interface DatasetExplorerProps {
  datasets: DatasetSummary[];
  error: string | null;
  loading: boolean;
  selectedDatasetId: string;
  onSelectDataset: (datasetId: string) => void;
}

export function DatasetExplorer({
  datasets,
  error,
  loading,
  selectedDatasetId,
  onSelectDataset,
}: DatasetExplorerProps) {
  const [metadata, setMetadata] = useState<DatasetMetadata | null>(null);
  const [schema, setSchema] = useState<SchemaContext | null>(null);
  const [selectedTableName, setSelectedTableName] = useState("");
  const [detailError, setDetailError] = useState<string | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const selectedDataset = datasets.find(
    (dataset) => dataset.id === selectedDatasetId
  );

  useEffect(() => {
    if (!selectedDatasetId || !selectedDataset?.availability.available) {
      setMetadata(null);
      setSchema(null);
      setDetailError(selectedDataset?.availability.reason ?? null);
      setDetailLoading(false);
      return;
    }

    let cancelled = false;
    setDetailLoading(true);
    setDetailError(null);

    Promise.all([getDataset(selectedDatasetId), getDatasetSchema(selectedDatasetId)])
      .then(([datasetMetadata, datasetSchema]) => {
        if (cancelled) {
          return;
        }
        setMetadata(datasetMetadata);
        setSchema(datasetSchema);
        setSelectedTableName((currentTableName) => {
          if (
            currentTableName &&
            datasetSchema.tables.some((table) => table.name === currentTableName)
          ) {
            return currentTableName;
          }
          return datasetSchema.tables[0]?.name ?? "";
        });
      })
      .catch((caughtError: unknown) => {
        if (!cancelled) {
          setDetailError(
            caughtError instanceof Error ? caughtError.message : "Failed to load dataset"
          );
        }
      })
      .finally(() => {
        if (!cancelled) {
          setDetailLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [selectedDataset, selectedDatasetId]);

  const selectedTable = useMemo(
    () => schema?.tables.find((table) => table.name === selectedTableName) ?? null,
    [schema, selectedTableName]
  );

  return (
    <section className="page-grid">
      <div className="content-stack">
        <header className="page-header">
          <div>
            <p className="eyebrow">Dataset inspection</p>
            <h2>Relational source overview</h2>
          </div>
          <span className="count-pill">{datasets.length} datasets</span>
        </header>

        {error ? <p className="error-message">{error}</p> : null}

        <section className="panel">
          <div className="panel-heading">
            <h3>Available datasets</h3>
            {loading ? <span className="muted">Loading</span> : null}
          </div>
          <div className="dataset-list">
            {datasets.map((dataset) => (
              <button
                className={
                  dataset.id === selectedDatasetId
                    ? "dataset-row selected"
                    : "dataset-row"
                }
                key={dataset.id}
                disabled={!dataset.availability.available}
                onClick={() => onSelectDataset(dataset.id)}
                type="button"
              >
                <span>
                  <strong>{dataset.name}</strong>
                  <small>{dataset.description}</small>
                  {!dataset.availability.available && dataset.availability.reason ? (
                    <small>{dataset.availability.reason}</small>
                  ) : null}
                </span>
                {dataset.development_only ? (
                  <span className="tag warning">development</span>
                ) : null}
              </button>
            ))}
          </div>
        </section>

        <section className="panel">
          <div className="panel-heading">
            <h3>Dataset metadata</h3>
            {detailLoading ? <span className="muted">Loading</span> : null}
          </div>
          {detailError ? <p className="error-message">{detailError}</p> : null}
          {metadata ? (
            <dl className="metadata-grid">
              <div>
                <dt>ID</dt>
                <dd>{metadata.id}</dd>
              </div>
              <div>
                <dt>Version</dt>
                <dd>{metadata.version ?? "n/a"}</dd>
              </div>
              <div>
                <dt>Database</dt>
                <dd>{metadata.database}</dd>
              </div>
              {metadata.ground_truth ? (
                <div>
                  <dt>Ground truth</dt>
                  <dd>{metadata.ground_truth.status ?? "n/a"}</dd>
                </div>
              ) : null}
            </dl>
          ) : null}
        </section>

        <section className="panel">
          <div className="panel-heading">
            <h3>Tables</h3>
            <span className="muted">{schema?.tables.length ?? 0} detected</span>
          </div>
          <div className="table-browser">
            <div className="table-list" aria-label="Schema tables">
              {schema?.tables.map((table) => (
                <button
                  className={
                    table.name === selectedTableName
                      ? "table-list-item selected"
                      : "table-list-item"
                  }
                  key={table.name}
                  onClick={() => setSelectedTableName(table.name)}
                  type="button"
                >
                  <span>{table.name}</span>
                  <small>{table.row_count ?? 0} rows</small>
                </button>
              ))}
            </div>
            <div className="table-detail">
              {selectedTable ? (
                <TableDetail table={selectedTable} foreignKeys={schema?.foreign_keys ?? []} />
              ) : (
                <p className="empty-state">Select a table to inspect columns.</p>
              )}
            </div>
          </div>
        </section>
      </div>
    </section>
  );
}

function TableDetail({
  foreignKeys,
  table,
}: {
  foreignKeys: ForeignKeyInfo[];
  table: TableInfo;
}) {
  const incomingForeignKeys = foreignKeys.filter(
    (foreignKey) => foreignKey.target_table === table.name
  );

  return (
    <div className="table-detail-stack">
      <div>
        <h4>{table.name}</h4>
        <p className="muted">{table.description ?? "No table description provided."}</p>
      </div>

      <div className="data-table-wrapper">
        <table className="data-table">
          <thead>
            <tr>
              <th>Column</th>
              <th>Type</th>
              <th>PK</th>
              <th>Nullable</th>
              <th>Description</th>
            </tr>
          </thead>
          <tbody>
            {table.columns.map((column) => (
              <tr key={column.name}>
                <td>{column.name}</td>
                <td>{column.data_type}</td>
                <td>{column.is_primary_key ? "yes" : ""}</td>
                <td>{column.nullable ? "yes" : "no"}</td>
                <td>{column.description ?? ""}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="relation-grid">
        <RelationList title="Outgoing foreign keys" foreignKeys={table.foreign_keys} />
        <RelationList title="Incoming foreign keys" foreignKeys={incomingForeignKeys} />
      </div>
    </div>
  );
}

function RelationList({
  foreignKeys,
  title,
}: {
  foreignKeys: ForeignKeyInfo[];
  title: string;
}) {
  return (
    <div className="relation-list">
      <h5>{title}</h5>
      {foreignKeys.length === 0 ? (
        <p className="muted">None</p>
      ) : (
        <ul>
          {foreignKeys.map((foreignKey) => (
            <li
              key={`${foreignKey.source_table}-${foreignKey.source_columns.join("-")}`}
            >
              <code>
                {foreignKey.source_table}.{foreignKey.source_columns.join(", ")}
              </code>{" "}
              to{" "}
              <code>
                {foreignKey.target_table}.{foreignKey.target_columns.join(", ")}
              </code>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
