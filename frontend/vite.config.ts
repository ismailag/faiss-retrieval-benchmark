import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development the API runs separately (`uv run vecbench serve`); the proxy keeps the
// browser on one origin, so the API needs no CORS. In production FastAPI serves the build.
export default defineConfig({
  plugins: [react()],
  server: {
    // The API starts imports only for its own page: it compares the page's origin with the host
    // the request names, so the proxy must not change that host.
    proxy: { "/api": { target: "http://127.0.0.1:8000", changeOrigin: false } },
  },
});
