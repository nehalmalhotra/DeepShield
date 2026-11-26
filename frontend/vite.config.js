import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// ── HTTPS for two laptops on one network (docs/RUNNING.md) ──────────────────
// A browser only gives a page the camera on https:// (or localhost). With the
// mkcert files present in ../certs/ the dev server serves HTTPS on all
// interfaces; without them it stays plain http://localhost as before.
const here = path.dirname(fileURLToPath(import.meta.url));
const certFile = process.env.DS_TLS_CERT || path.resolve(here, "../certs/deepshield.pem");
const keyFile = process.env.DS_TLS_KEY || path.resolve(here, "../certs/deepshield-key.pem");
const https = fs.existsSync(certFile) && fs.existsSync(keyFile)
  ? { cert: fs.readFileSync(certFile), key: fs.readFileSync(keyFile) }
  : undefined;

// The backend (uvicorn) runs HTTPS with the same certificate when https is
// on. secure:false because Node does not trust the mkcert CA by default; the
// hop is 127.0.0.1 -> 127.0.0.1.
const backend = process.env.DS_BACKEND_URL
  || (https ? "https://127.0.0.1:8000" : "http://127.0.0.1:8000");
// LiveKit's signal port has no TLS of its own, so browsers reach it through
// this server: wss://<this-host>:5173/livekit -> ws://127.0.0.1:7880.
// (WebRTC media itself goes straight to LiveKit's RTC ports.)
const livekit = process.env.DS_LIVEKIT_URL || "http://127.0.0.1:7880";

const toBackend = { target: backend, changeOrigin: true, secure: false };

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: true,
    https,
    host: https ? true : "localhost",
    proxy: {
      "/auth": toBackend,
      "/enroll": toBackend,
      // ws: true so /call/monitor and /call/signal WebSockets are proxied
      // too, not just the REST routes under /call.
      "/call": { ...toBackend, ws: true },
      "/livekit": {
        target: livekit,
        changeOrigin: true,
        ws: true,
        rewrite: (p) => p.replace(/^\/livekit/, ""),
      },
    },
  },
});
