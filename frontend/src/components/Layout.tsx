import { useEffect, useState, type ReactNode } from "react";

import { usePersistentSidebarState } from "../hooks/usePersistentSidebarState";

export type ActivePage = "datasets" | "workflow" | "settings";

interface LayoutProps {
  activePage: ActivePage;
  children: ReactNode;
  metadata: ReactNode;
  onPageChange: (page: ActivePage) => void;
}

interface NavigationItem {
  id: ActivePage;
  label: string;
  description: string;
  shortLabel: string;
}

const LEFT_SIDEBAR_STORAGE_KEY = "ocel-agent-lab:left-sidebar-collapsed";
const RIGHT_SIDEBAR_STORAGE_KEY = "ocel-agent-lab:right-sidebar-collapsed";
const NARROW_LAYOUT_QUERY = "(max-width: 900px)";

const navigationItems: NavigationItem[] = [
  {
    id: "datasets",
    label: "Datasets",
    description: "SQLite sources and schema context",
    shortLabel: "D",
  },
  {
    id: "workflow",
    label: "Workflow Runs",
    description: "Process selection, extraction and results",
    shortLabel: "W",
  },
  {
    id: "settings",
    label: "Settings",
    description: "Local LLM access and session safeguards",
    shortLabel: "S",
  },
];

export function Layout({
  activePage,
  children,
  metadata,
  onPageChange,
}: LayoutProps) {
  const [leftCollapsed, setLeftCollapsed] = usePersistentSidebarState(
    LEFT_SIDEBAR_STORAGE_KEY
  );
  const [rightCollapsed, setRightCollapsed] = usePersistentSidebarState(
    RIGHT_SIDEBAR_STORAGE_KEY
  );
  const isNarrowLayout = useMediaQuery(NARROW_LAYOUT_QUERY);
  const [leftOverlayOpen, setLeftOverlayOpen] = useState(false);
  const [rightOverlayOpen, setRightOverlayOpen] = useState(false);

  useEffect(() => {
    if (!isNarrowLayout) {
      setLeftOverlayOpen(false);
      setRightOverlayOpen(false);
    }
  }, [isNarrowLayout]);

  useEffect(() => {
    if (!isNarrowLayout || (!leftOverlayOpen && !rightOverlayOpen)) {
      return;
    }

    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setLeftOverlayOpen(false);
        setRightOverlayOpen(false);
      }
    };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [isNarrowLayout, leftOverlayOpen, rightOverlayOpen]);

  const leftExpanded = isNarrowLayout ? leftOverlayOpen : !leftCollapsed;
  const rightExpanded = isNarrowLayout ? rightOverlayOpen : !rightCollapsed;
  const overlayOpen = isNarrowLayout && (leftOverlayOpen || rightOverlayOpen);

  const toggleLeftSidebar = () => {
    if (isNarrowLayout) {
      setRightOverlayOpen(false);
      setLeftOverlayOpen((current) => !current);
      return;
    }
    setLeftCollapsed((current) => !current);
  };

  const toggleRightSidebar = () => {
    if (isNarrowLayout) {
      setLeftOverlayOpen(false);
      setRightOverlayOpen((current) => !current);
      return;
    }
    setRightCollapsed((current) => !current);
  };

  const handlePageChange = (page: ActivePage) => {
    onPageChange(page);
    if (isNarrowLayout) {
      setLeftOverlayOpen(false);
    }
  };

  return (
    <div
      className={[
        "dashboard-shell",
        leftCollapsed ? "left-sidebar-collapsed" : "",
        rightCollapsed ? "right-sidebar-collapsed" : "",
      ]
        .filter(Boolean)
        .join(" ")}
    >
      <div className="mobile-sidebar-controls" aria-label="Workspace panels">
        <button
          aria-controls="dashboard-navigation"
          aria-expanded={leftOverlayOpen}
          aria-label={
            leftOverlayOpen ? "Close navigation sidebar" : "Open navigation sidebar"
          }
          className="mobile-sidebar-button"
          onClick={toggleLeftSidebar}
          type="button"
        >
          <span aria-hidden="true">☰</span>
          <span>Navigation</span>
        </button>
        <button
          aria-controls="run-details-panel"
          aria-expanded={rightOverlayOpen}
          aria-label={
            rightOverlayOpen
              ? "Close run details sidebar"
              : "Open run details sidebar"
          }
          className="mobile-sidebar-button"
          onClick={toggleRightSidebar}
          type="button"
        >
          <span>Run details</span>
          <span aria-hidden="true">›</span>
        </button>
      </div>

      <aside
        aria-hidden={
          isNarrowLayout && !leftOverlayOpen ? true : undefined
        }
        aria-label="Dashboard navigation"
        className={[
          "sidebar",
          leftExpanded ? "is-expanded" : "is-collapsed",
          leftOverlayOpen ? "is-mobile-open" : "",
        ]
          .filter(Boolean)
          .join(" ")}
        id="dashboard-navigation"
        inert={isNarrowLayout && !leftOverlayOpen ? true : undefined}
      >
        <div className="sidebar-header">
          <div className="brand-block">
            {leftExpanded ? (
              <>
                <p className="eyebrow">Research prototype</p>
                <h1>OCEL Agent Lab</h1>
              </>
            ) : (
              <span className="compact-brand" aria-label="OCEL Agent Lab">
                OAL
              </span>
            )}
          </div>
          <button
            aria-controls="dashboard-navigation"
            aria-expanded={leftExpanded}
            aria-label={
              leftExpanded ? "Collapse navigation sidebar" : "Expand navigation sidebar"
            }
            className="sidebar-toggle-button"
            onClick={toggleLeftSidebar}
            title={leftExpanded ? "Collapse navigation" : "Expand navigation"}
            type="button"
          >
            <span aria-hidden="true">{leftExpanded ? "‹" : "›"}</span>
          </button>
        </div>

        <nav className="sidebar-nav" aria-label="Primary navigation">
          {navigationItems.map((item) => {
            const active = activePage === item.id;
            return (
              <button
                aria-current={active ? "page" : undefined}
                aria-label={item.label}
                className={active ? "nav-item active" : "nav-item"}
                key={item.id}
                onClick={() => handlePageChange(item.id)}
                title={!leftExpanded ? item.label : undefined}
                type="button"
              >
                <span className="nav-item-icon" aria-hidden="true">
                  {item.shortLabel}
                </span>
                {leftExpanded ? (
                  <span className="nav-item-copy">
                    <span>{item.label}</span>
                    <small>{item.description}</small>
                  </span>
                ) : null}
              </button>
            );
          })}
        </nav>
      </aside>

      <main className="workspace">{children}</main>

      <aside
        aria-hidden={
          isNarrowLayout && !rightOverlayOpen ? true : undefined
        }
        aria-label="Run details"
        className={[
          "metadata-panel",
          rightExpanded ? "is-expanded" : "is-collapsed",
          rightOverlayOpen ? "is-mobile-open" : "",
        ]
          .filter(Boolean)
          .join(" ")}
        id="run-details-panel"
        inert={isNarrowLayout && !rightOverlayOpen ? true : undefined}
      >
        {rightExpanded ? (
          <>
            <div className="inspector-header">
              <div>
                <p className="eyebrow">Inspector</p>
                <h2>Run details</h2>
              </div>
              <button
                aria-controls="run-details-panel"
                aria-expanded={true}
                aria-label="Collapse run details sidebar"
                className="sidebar-toggle-button"
                onClick={toggleRightSidebar}
                title="Collapse run details"
                type="button"
              >
                <span aria-hidden="true">›</span>
              </button>
            </div>
            {metadata}
          </>
        ) : (
          <button
            aria-controls="run-details-panel"
            aria-expanded={false}
            aria-label="Expand run details sidebar"
            className="inspector-rail-button"
            onClick={toggleRightSidebar}
            title="Expand run details"
            type="button"
          >
            <span aria-hidden="true">‹</span>
            <span>Run details</span>
          </button>
        )}
      </aside>

      {overlayOpen ? (
        <button
          aria-label="Close open sidebar"
          className="sidebar-backdrop"
          onClick={() => {
            setLeftOverlayOpen(false);
            setRightOverlayOpen(false);
          }}
          type="button"
        />
      ) : null}
    </div>
  );
}

function useMediaQuery(query: string) {
  const [matches, setMatches] = useState(() => window.matchMedia(query).matches);

  useEffect(() => {
    const mediaQuery = window.matchMedia(query);
    const updateMatch = () => setMatches(mediaQuery.matches);
    updateMatch();
    mediaQuery.addEventListener("change", updateMatch);
    return () => mediaQuery.removeEventListener("change", updateMatch);
  }, [query]);

  return matches;
}
