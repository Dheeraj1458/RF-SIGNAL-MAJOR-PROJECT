import path from "node:path";
import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv } from "vite";

const rootDir = path.dirname(fileURLToPath(import.meta.url));

// Defence-in-depth headers for the dev / preview servers. In production, set the same
// (plus a Content-Security-Policy and HSTS) on the web server that serves dist/.
const securityHeaders = {
  "X-Content-Type-Options": "nosniff",
  "X-Frame-Options": "DENY",
  "Referrer-Policy": "no-referrer",
  "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
};

export default defineConfig(({ mode }) => {
  // Only VITE_* keys are read; nothing else from the environment reaches the bundle.
  const env = loadEnv(mode, rootDir, "VITE_");
  const port = Number(env.VITE_DEV_PORT) || 5173;
  const proxy = {
    // Used when VITE_API_URL is empty: the browser calls same-origin /api and Vite forwards it.
    "/api": { target: env.VITE_DEV_PROXY_TARGET || "http://127.0.0.1:8000", changeOrigin: true },
  };
  return {
  plugins: [react()],
  resolve: {
    alias: { "@": path.resolve(rootDir, "src") },
  },
  // Bound to localhost by default; `--host` exposes the dev server to the network.
  server: { port, strictPort: true, host: env.VITE_DEV_HOST || "localhost", headers: securityHeaders, proxy },
  preview: { port: 4173, host: env.VITE_DEV_HOST || "localhost", headers: securityHeaders, proxy },
  optimizeDeps: {
    include: ["plotly.js-dist-min"],
  },
  build: {
    // Plotly is split into its own lazily-loaded chunk (~4.7 MB, ~1.4 MB gzip).
    chunkSizeWarningLimit: 5000,
  },
};
});
