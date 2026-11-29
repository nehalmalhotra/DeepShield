import { defineConfig } from "vite";
import fs from "node:fs";
import { fileURLToPath } from "node:url";

const certDir = fileURLToPath(new URL("../certs/", import.meta.url));
import react from "@vitejs/plugin-react";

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
    proxy: {
      "/auth": {
        target: "https://127.0.0.1:8000",
        changeOrigin: true,
        secure: false,
      },
      "/config": {
        target: "https://127.0.0.1:8000",
        changeOrigin: true,
        secure: false,
      },
      "/profile": {
        target: "https://127.0.0.1:8000",
        changeOrigin: true,
        secure: false,
      },
      "/enroll": {
        target: "https://127.0.0.1:8000",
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
      // ws: true so /call/monitor and /call/signal WebSockets are proxied
      // too, not just the REST routes under /call.
      "/call": {
        target: "https://127.0.0.1:8000",
        changeOrigin: true,
        secure: false,
        ws: true,
      },
    },
  },
});