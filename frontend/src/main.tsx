import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import App from "./App";
import { LLMSessionSettingsProvider } from "./llmSessionSettings";
import "./styles.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <LLMSessionSettingsProvider>
      <App />
    </LLMSessionSettingsProvider>
  </StrictMode>
);
