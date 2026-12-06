import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The built UI goes into the Python package, which bundles it into the wheel;
// `oml serve` (Phase 1) serves it and the API from 127.0.0.1.
export default defineConfig({
  plugins: [react()],
  // Relative asset URLs ("./assets/…"): one build works at / and under any path prefix a
  // reverse proxy strips, which a fixed base could not, since the wheel ships one build.
  base: "./",
  build: {
    outDir: "../src/openmotionlabel/web",
    emptyOutDir: true,
    // three.js makes one ~1.2 MB bundle; it is served from 127.0.0.1, so size is not a concern.
    chunkSizeWarningLimit: 1600,
  },
  server: {
    proxy: { "/api": "http://127.0.0.1:8765" },
  },
});
