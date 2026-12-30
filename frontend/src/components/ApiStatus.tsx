import { useEffect, useState } from "react";

import { getHealth } from "../api";

type ApiState = "checking" | "online" | "offline";

export function ApiStatus() {
  const [state, setState] = useState<ApiState>("checking");

  useEffect(() => {
    let cancelled = false;

    getHealth()
      .then((health) => {
        if (!cancelled) {
          setState(health.status === "ok" ? "online" : "offline");
        }
      })
      .catch(() => {
        if (!cancelled) {
          setState("offline");
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);

  const label =
    state === "online"
      ? "Connected"
      : state === "offline"
        ? "Not connected"
        : "Checking";

  return (
    <section className="status-panel" aria-labelledby="api-status-title">
      <div>
        <h2 id="api-status-title">API status</h2>
        <p>FastAPI backend health endpoint via <code>/health</code></p>
      </div>
      <span className={`status-badge status-${state}`}>{label}</span>
    </section>
  );
}