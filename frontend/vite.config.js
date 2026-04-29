import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      // All /register/* and /verify requests → FastAPI on port 8000
      "/register": {
        target: "http://localhost:8000",
        changeOrigin: true,
        secure: false,
      },
      "/verify": {
        target: "http://localhost:8000",
        changeOrigin: true,
        secure: false,
      },
    },
  },
});