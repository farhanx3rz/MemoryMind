import { StrictMode } from "react"
import { createRoot } from "react-dom/client"
import "@/index.css"
import { PopupApp } from "@/views/popup/PopupApp"

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <PopupApp />
  </StrictMode>
)
