import { defineConfig } from "vite";
import fs from "node:fs";
import { fileURLToPath } from "node:url";

const certDir = fileURLToPath(new URL("../certs/", import.meta.url));
import react from "@vitejs/plugin-react";

// The dev certificate is generated per machine and never committed
// (README, "Run the frontend"). Only the dev server needs it: `vite build`
// and Vitest run without one. Fail with the fix, not a bare ENOENT.
function devCertificate() {
  for (const name of ["deepshield-key.pem", "deepshield.pem"]) {
    if (!fs.existsSync(certDir + name)) {
      throw new Error(
        `Missing certs/${name}. Generate a local dev certificate first:\n`
        + "  mkcert -install\n"
        + "  mkcert -key-file certs/deepshield-key.pem -cert-file certs/deepshield.pem "
        + "localhost 127.0.0.1 <your-LAN-IP>\n"
        + "(run from the repository root; see README.md, \"Run the frontend\").",
      );
    }
  }
  return {
    key: fs.readFileSync(certDir + "deepshield-key.pem"),
    cert: fs.readFileSync(certDir + "deepshield.pem"),
  };
}

// FastAPI (Uvicorn) runs plain HTTP on port 8000.
const BACKEND_HTTP = "http://localhost:8000";
const BACKEND_WS = "ws://localhost:8000";

// https://vitejs.dev/config/
export default defineConfig(({ command }) => ({
  plugins: [react()],
  server: {
    host: true,
    https: command === "serve" && !process.env.VITEST ? devCertificate() : undefined,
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
}));