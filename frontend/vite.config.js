import { defineConfig } from "vite";
import fs from "node:fs";
import { fileURLToPath } from "node:url";

const certDir = fileURLToPath(new URL("../certs/", import.meta.url));
import react from "@vitejs/plugin-react";

// FastAPI (Uvicorn) serves HTTPS locally with the development certificate.
const BACKEND_HTTPS = "https://127.0.0.1:8000";
const BACKEND_WSS = "wss://127.0.0.1:8000";

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    host: true,
    https: {
   key: fs.readFileSync(certDir + "deepshield-key.pem"),
  cert: fs.readFileSync(certDir + "deepshield.pem"),
},
    port: 5173,
    // The backend uses a local development certificate, so disable upstream
    // certificate verification for these local HTTPS/WSS proxy connections.
    proxy: {
      "/auth": {
        target: BACKEND_HTTPS,
        changeOrigin: true,
        secure: false,
      },
      "/config": {
        target: BACKEND_HTTPS,
        changeOrigin: true,
        secure: false,
      },
      "/profile": {
        target: BACKEND_HTTPS,
        changeOrigin: true,
        secure: false,
      },
      "/enroll": {
        target: BACKEND_HTTPS,
        changeOrigin: true,
        secure: false,
        configure(proxy, options) {
          proxy.on("error", (error, request) => {
            const requestId = request?.headers?.["x-request-id"] || "unavailable";
            console.error(
              `[vite proxy] ${request?.method || "?"} ${request?.url || "/"} `
              + `request_id=${requestId} target=${options.target} `
              + `code=${error.code || "unknown"} message=${error.message}`,
            );
          });
        },
      },
      // The two WebSocket routes come first: Vite uses the first matching
      // entry, and "/call" below would otherwise also match them.
      "/call/monitor": {
        target: BACKEND_WSS,
        changeOrigin: true,
        ws: true,
        secure: false,
      },
      "/call/signal": {
        target: BACKEND_WSS,
        changeOrigin: true,
        ws: true,
        secure: false,
      },
      // REST routes under /call (rooms, join-verify, me, ...).
      "/call": {
        target: BACKEND_HTTPS,
        changeOrigin: true,
        secure: false,
      },
    },
  },
});