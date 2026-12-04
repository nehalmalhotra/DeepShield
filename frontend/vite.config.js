import { defineConfig } from "vite";
import fs from "node:fs";
import process from "node:process";
import react from "@vitejs/plugin-react";

const BACKEND_HTTP = "http://127.0.0.1:8000";
const BACKEND_WS = "ws://127.0.0.1:8000";

function devCertificate() {
  return {
    key: fs.readFileSync(new URL("../certs/deepshield-key.pem", import.meta.url)),
    cert: fs.readFileSync(new URL("../certs/deepshield.pem", import.meta.url)),
  };
}

// https://vitejs.dev/config/
export default defineConfig(({ command }) => ({
  plugins: [react()],
  server: {
    host: true,
    https: command === "serve" && !process.env.VITEST ? devCertificate() : undefined,
    port: 5173,
    proxy: {
      "/auth": {
        target: BACKEND_HTTP,
        changeOrigin: true,
      },
      "/config": {
        target: BACKEND_HTTP,
        changeOrigin: true,
      },
      "/profile": {
        target: BACKEND_HTTP,
        changeOrigin: true,
      },
      "/enroll": {
        target: BACKEND_HTTP,
        changeOrigin: true,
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
        target: BACKEND_WS,
        changeOrigin: true,
        ws: true,
      },
      "/call/signal": {
        target: BACKEND_WS,
        changeOrigin: true,
        ws: true,
      },
      // REST routes under /call (rooms, join-verify, me, ...).
      "/call": {
        target: BACKEND_HTTP,
        changeOrigin: true,
      },
    },
  },
}));