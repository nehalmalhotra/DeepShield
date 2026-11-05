import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/auth": {
        target: "http://localhost:8000",
        changeOrigin: true,
        secure: false,
      },
      "/enroll": {
        target: "http://localhost:8000",
        changeOrigin: true,
        secure: false,
      },
      // ws: true so /call/monitor and /call/signal WebSockets are proxied
      // too, not just the REST routes under /call.
      "/call": {
        target: "http://localhost:8000",
        changeOrigin: true,
        secure: false,
        ws: true,
      },
    },
  },
});