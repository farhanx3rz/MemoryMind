import { StrictMode } from "react"
import { createRoot } from "react-dom/client"
import "@/index.css"
import { ResearchApp } from "@/views/research/ResearchApp"

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ResearchApp />
  </StrictMode>
)
