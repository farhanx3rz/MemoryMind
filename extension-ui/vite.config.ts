import { resolve } from "node:path"
import tailwindcss from "@tailwindcss/vite"
import react from "@vitejs/plugin-react"
import { defineConfig } from "vite"

export default defineConfig(({ mode }) => {
  const isExtensionBuild = mode === "extension"

  return {
    base: "./",
    publicDir: isExtensionBuild ? false : "public",
    plugins: [react(), tailwindcss()],
    resolve: {
      alias: {
        "@": resolve(import.meta.dirname, "./src"),
      },
    },
    build: isExtensionBuild
      ? {
          outDir: resolve(import.meta.dirname, "../extension"),
          emptyOutDir: false,
          sourcemap: false,
          rollupOptions: {
            input: {
              popup: resolve(import.meta.dirname, "popup/popup.html"),
              research: resolve(import.meta.dirname, "research/research.html"),
              pdf: resolve(import.meta.dirname, "pdfsummarizer/pdf.html"),
            },
          },
        }
      : {
          outDir: resolve(import.meta.dirname, "dist"),
          emptyOutDir: true,
        },
  }
})
