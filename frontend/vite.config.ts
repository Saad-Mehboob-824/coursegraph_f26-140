import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// /api/* goes to the FastAPI backend (uvicorn on :8000) with the /api prefix removed,
// so the browser only ever talks to the dev server.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: process.env.API_URL ?? "http://localhost:8000",
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
    },
  },
});
