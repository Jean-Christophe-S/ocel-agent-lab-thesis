import { useEffect, useState } from "react";

export function usePersistentSidebarState(
  storageKey: string,
  defaultCollapsed = false
) {
  const [collapsed, setCollapsed] = useState(() => {
    try {
      const storedValue = window.localStorage.getItem(storageKey);
      return storedValue === null ? defaultCollapsed : storedValue === "true";
    } catch {
      return defaultCollapsed;
    }
  });

  useEffect(() => {
    try {
      window.localStorage.setItem(storageKey, String(collapsed));
    } catch {
      // The layout remains usable when storage is unavailable or blocked.
    }
  }, [collapsed, storageKey]);

  return [collapsed, setCollapsed] as const;
}
