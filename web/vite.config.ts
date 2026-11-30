import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "dist",
    emptyOutDir: true,
    // Un solo bundle: la aplicación es pequeña y así el primer pintado no espera
    // una cascada de peticiones. El artefacto se trae por separado desde /api.
    rollupOptions: { output: { manualChunks: undefined } },
  },
  server: {
    port: 5173,
    // En desarrollo con `npm run dev`, las peticiones a /api van al Worker local
    // (`npx wrangler dev --port 8787`). Así se trabaja con recarga en caliente
    // del frontend contra la API real.
    proxy: { "/api": { target: "http://127.0.0.1:8787", changeOrigin: true } },
  },
});
