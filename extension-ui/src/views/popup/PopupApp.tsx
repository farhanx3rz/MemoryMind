import { useEffect, useState } from "react"
import type { ConnectionState } from "@/components/AppHeader"
import { TooltipProvider } from "@/components/ui/tooltip"
import {
  getProviderStatus,
  isExtensionRuntime,
  storageService,
  type ProviderStatusResponse,
} from "@/lib/api"
import { getProviderDisplayName } from "@/lib/chrome-helpers"
import { STORAGE_KEYS } from "@/lib/config"
import { useTheme } from "@/lib/theme"
import { ActivationView } from "./ActivationView"
import { LoadingView } from "./LoadingView"
import { MainView } from "./MainView"
import { PREVIEW_PROVIDER_STATUS, type PreviewMode } from "./preview-data"
import { SettingsView } from "./SettingsView"
import { SummarizeView } from "./SummarizeView"

type PopupViewId = "loading" | "activation" | "main" | "settings" | "summarize"

function resolvePreviewParam(): PreviewMode | null {
  if (isExtensionRuntime()) return null
  const param = new URLSearchParams(window.location.search).get("preview")
  if (
    param === "loading" ||
    param === "activation" ||
    param === "main" ||
    param === "answer" ||
    param === "settings" ||
    param === "summarize"
  ) {
    return param
  }
  return null
}

export function PopupApp() {
  const { theme, toggleTheme } = useTheme()
  const preview = resolvePreviewParam()

  const [view, setView] = useState<PopupViewId>(() => {
    if (preview === "loading") return "loading"
    if (preview === "activation") return "activation"
    if (preview === "settings") return "settings"
    if (preview === "summarize") return "summarize"
    if (preview === "main" || preview === "answer") return "main"
    return "loading"
  })

  const [providerStatus, setProviderStatus] = useState<ProviderStatusResponse | null>(
    preview ? PREVIEW_PROVIDER_STATUS : null
  )
  const [isOnline, setIsOnline] = useState(true)
  const [bootstrapError, setBootstrapError] = useState<string | null>(null)

  useEffect(() => {
    if (preview) return

    let cancelled = false
    const hydrate = async () => {
      const wasActivated = await storageService.get<boolean>(STORAGE_KEYS.ACTIVATED, false)
      try {
        const statusData = await getProviderStatus()
        if (cancelled) return
        const isAct = Boolean(statusData?.is_activated)
        await storageService.set(STORAGE_KEYS.ACTIVATED, isAct)
        await storageService.set(STORAGE_KEYS.CONFIG, statusData)
        setProviderStatus(statusData)
        setIsOnline(true)
        setView(isAct ? "main" : "activation")
      } catch {
        if (cancelled) return
        setIsOnline(false)
        if (wasActivated) {
          const cached = await storageService.get<ProviderStatusResponse | null>(
            STORAGE_KEYS.CONFIG,
            null
          )
          setProviderStatus(cached)
          setBootstrapError(
            "MemoryMind backend is offline. Start the backend server to ask questions."
          )
          setView("main")
        } else {
          setBootstrapError(
            "MemoryMind backend is offline. Start the backend server and try again."
          )
          setView("activation")
        }
      }
    }

    void hydrate()
    return () => {
      cancelled = true
    }
  }, [preview])

  const activeProvider = providerStatus?.active_provider || "none"
  const connectionState: ConnectionState = !isOnline
    ? "offline"
    : providerStatus?.is_activated
      ? "active"
      : "unconfigured"
  const connectionLabel = !isOnline
    ? "Backend offline"
    : providerStatus?.is_activated
      ? `${getProviderDisplayName(activeProvider)} \u00b7 Ready`
      : "Not configured"

  return (
    <TooltipProvider>
      <main className="w-[380px] min-h-[240px] bg-background text-foreground">
        {view === "loading" && <LoadingView />}

        {view === "activation" && (
          <ActivationView
            theme={theme}
            onToggleTheme={toggleTheme}
            initialError={bootstrapError}
            onActivated={(status) => {
              setProviderStatus(status)
              setIsOnline(true)
              setBootstrapError(null)
              setView("main")
            }}
          />
        )}

        {view === "main" && (
          <MainView
            theme={theme}
            onToggleTheme={toggleTheme}
            connectionState={connectionState}
            connectionLabel={connectionLabel}
            initialError={bootstrapError}
            previewWithAnswer={preview === "answer"}
            onOpenSettings={() => setView("settings")}
            onOpenSummarize={() => setView("summarize")}
          />
        )}

        {view === "settings" && (
          <SettingsView
            theme={theme}
            onToggleTheme={toggleTheme}
            onBack={() => setView("main")}
            onDeactivated={() => {
              setProviderStatus(null)
              setView("activation")
            }}
            onProviderUpdated={(status) => {
              setProviderStatus(status)
              setIsOnline(true)
            }}
          />
        )}

        {view === "summarize" && (
          <SummarizeView
            theme={theme}
            onToggleTheme={toggleTheme}
            onBack={() => setView("main")}
          />
        )}
      </main>
    </TooltipProvider>
  )
}
