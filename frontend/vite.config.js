import { defineConfig } from "vite";
import fs from "node:fs";
import { fileURLToPath } from "node:url";

const certDir = fileURLToPath(new URL("../certs/", import.meta.url));
import react from "@vitejs/plugin-react";

// FastAPI (Uvicorn) runs plain HTTP on port 8000.
const BACKEND_HTTP = "http://localhost:8000";
const BACKEND_WS = "ws://localhost:8000";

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
    // The browser reaches Vite over HTTPS (getUserMedia needs a secure
    // origin; see server.https above). Vite reaches FastAPI over PLAIN
    // HTTP: Uvicorn serves no TLS, so an https:// or wss:// target fails
    // with EPROTO "wrong version number".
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
});