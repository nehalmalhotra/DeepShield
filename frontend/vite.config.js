import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/auth": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
        secure: false,
      },
      "/profile": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
        secure: false,
      },
      "/enroll": {
        target: "http://127.0.0.1:8000",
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
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
        secure: false,
        ws: true,
      },
    },
  },
});