import { StrictMode } from "react"
import { createRoot } from "react-dom/client"
import "@/index.css"
import { PdfApp } from "@/views/pdf/PdfApp"

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <PdfApp />
  </StrictMode>
)
