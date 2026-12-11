import { StrictMode } from "react"
import { createRoot } from "react-dom/client"
import "@/index.css"
import { ShowcaseApp } from "@/views/showcase/ShowcaseApp"

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ShowcaseApp />
  </StrictMode>
)
