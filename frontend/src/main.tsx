import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/geist/index.css";
import "@fontsource-variable/geist-mono/index.css";
import { App } from "./App";
import "./styles/base.css";
import "./styles/controls.css";
import "./styles/workspace.css";
import "./styles/pages.css";
import "./styles/space.css";
import "./styles/projection.css";
import "./styles/tables.css";
import "./styles/dashboard.css";
import { applyTheme } from "./theme";

applyTheme(document.documentElement);

const root = document.getElementById("root");
if (!root) throw new Error("index.html has no #root element");

createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
