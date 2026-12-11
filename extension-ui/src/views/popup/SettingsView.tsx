import { useEffect, useState } from "react"
import { AlertCircle, CheckCircle2, Trash2 } from "lucide-react"
import { AppHeader, type ConnectionState } from "@/components/AppHeader"
import { PasswordInput } from "@/components/PasswordInput"
import { Alert, AlertDescription } from "@/components/ui/alert"
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { Field, FieldDescription, FieldGroup, FieldLabel } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Separator } from "@/components/ui/separator"
import { Spinner } from "@/components/ui/spinner"
import {
  configureProvider,
  getProviderStatus,
  isExtensionRuntime,
  removeProviderCredentials,
  storageService,
  testProviderConnection,
  type ProviderStatusResponse,
} from "@/lib/api"
import { getProviderDisplayName, PROVIDER_ITEMS } from "@/lib/chrome-helpers"
import { STORAGE_KEYS } from "@/lib/config"
import type { ThemeMode } from "@/lib/theme"
import { PREVIEW_PROVIDER_STATUS } from "./preview-data"

interface SettingsViewProps {
  theme: ThemeMode
  onToggleTheme: () => void
  onBack: () => void
  onDeactivated: () => void
  onProviderUpdated: (status: ProviderStatusResponse) => void
}

export function SettingsView({
  theme,
  onToggleTheme,
  onBack,
  onDeactivated,
  onProviderUpdated,
}: SettingsViewProps) {
  const [providerData, setProviderData] = useState<ProviderStatusResponse | null>(null)
  const [isOnline, setIsOnline] = useState(true)

  const [selectedProvider, setSelectedProvider] = useState("grok")
  const [apiKey, setApiKey] = useState("")
  const [ollamaUrl, setOllamaUrl] = useState("http://localhost:11434")
  const [ollamaModel, setOllamaModel] = useState("llama3.1")

  const [isTesting, setIsTesting] = useState(false)
  const [isSaving, setIsSaving] = useState(false)
  const [isRemoving, setIsRemoving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [statusMsg, setStatusMsg] = useState<string | null>(null)

  const loadSettings = async () => {
    if (!isExtensionRuntime()) {
      setProviderData(PREVIEW_PROVIDER_STATUS)
      setSelectedProvider(PREVIEW_PROVIDER_STATUS.active_provider || "grok")
      setIsOnline(true)
      return
    }

    try {
      const data = await getProviderStatus()
      setProviderData(data)
      setIsOnline(true)
      await storageService.set(STORAGE_KEYS.CONFIG, data)
      await storageService.set(STORAGE_KEYS.ACTIVATED, Boolean(data.is_activated))
      if (data.active_provider && data.providers?.[data.active_provider]) {
        setSelectedProvider(data.active_provider)
      }
    } catch {
      setIsOnline(false)
      const cached = await storageService.get<ProviderStatusResponse | null>(
        STORAGE_KEYS.CONFIG,
        null
      )
      setProviderData(cached)
      if (cached?.active_provider) {
        setSelectedProvider(cached.active_provider)
      }
    }
  }

  useEffect(() => {
    void loadSettings()
  }, [])

  const isActivated = Boolean(providerData?.is_activated)
  const activeProvider = providerData?.active_provider || "none"
  const activeInfo = providerData?.providers?.[activeProvider] || {}

  const connectionState: ConnectionState = !isOnline
    ? "offline"
    : isActivated
      ? "active"
      : "unconfigured"

  const statusText = !isOnline
    ? "Backend unreachable"
    : isActivated
      ? "Active and verified"
      : "Not configured"

  const isSameAsActive = selectedProvider === activeProvider

  const handleTest = async () => {
    setError(null)
    setStatusMsg(null)
    setIsTesting(true)
    try {
      const res = await testProviderConnection({
        provider: selectedProvider,
        apiKey: apiKey.trim() || null,
        model: selectedProvider === "ollama" ? ollamaModel.trim() : null,
        baseUrl: selectedProvider === "ollama" ? ollamaUrl.trim() : null,
      })
      setStatusMsg(res.message || "Connection verified.")
    } catch (err) {
      setError(err instanceof Error ? err.message : "Connection test failed.")
    } finally {
      setIsTesting(false)
    }
  }

  const handleSave = async () => {
    setError(null)
    setStatusMsg(null)
    setIsSaving(true)
    try {
      const res = await configureProvider({
        provider: selectedProvider,
        apiKey: apiKey.trim() || null,
        model: selectedProvider === "ollama" ? ollamaModel.trim() : null,
        baseUrl: selectedProvider === "ollama" ? ollamaUrl.trim() : null,
        testFirst: true,
      })
      await storageService.set(STORAGE_KEYS.ACTIVATED, true)
      await storageService.set(STORAGE_KEYS.CONFIG, res)
      await storageService.set(STORAGE_KEYS.LAST_VERIFIED, Date.now())

      setApiKey("")
      setProviderData(res)
      onProviderUpdated(res)
      setStatusMsg(`Activated ${getProviderDisplayName(selectedProvider)}.`)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to switch provider.")
    } finally {
      setIsSaving(false)
    }
  }

  const handleRemove = async () => {
    setError(null)
    setStatusMsg(null)
    setIsRemoving(true)
    try {
      const res = await removeProviderCredentials(selectedProvider)
      await storageService.set(STORAGE_KEYS.CONFIG, res)
      if (!res.is_activated) {
        await storageService.set(STORAGE_KEYS.ACTIVATED, false)
        onDeactivated()
      } else {
        setProviderData(res)
        onProviderUpdated(res)
        setStatusMsg(`Removed credentials for ${getProviderDisplayName(selectedProvider)}.`)
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to remove credentials.")
    } finally {
      setIsRemoving(false)
    }
  }

  return (
    <div className="mm-view-enter flex flex-col gap-3 p-3.5">
      <AppHeader
        title="Provider settings"
        status={connectionState}
        statusLabel={statusText}
        theme={theme}
        onToggleTheme={onToggleTheme}
        onBack={onBack}
        compact
      />

      {/* Current Provider Summary */}
      <Card className="rounded-xl py-0 shadow-sm">
        <CardContent className="flex flex-col gap-2.5 p-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-muted-foreground">
              Active connection
            </span>
            <span className="inline-flex items-center gap-1.5 text-xs font-medium text-foreground">
              <span
                className={`size-1.5 rounded-full ${
                  connectionState === "active"
                    ? "bg-[var(--status-ok)]"
                    : connectionState === "offline"
                      ? "bg-[var(--status-warn)]"
                      : "bg-[var(--status-err)]"
                }`}
              />
              {connectionState === "active"
                ? "Active"
                : connectionState === "offline"
                  ? "Needs attention"
                  : "Not configured"}
            </span>
          </div>

          <div className="flex flex-col gap-1.5 rounded-lg bg-secondary/70 p-2.5 text-xs">
            <div className="flex items-center justify-between gap-2">
              <span className="text-muted-foreground">Provider</span>
              <span className="font-medium text-foreground">
                {getProviderDisplayName(activeProvider)}
              </span>
            </div>
            {activeInfo.model && activeProvider !== "none" && (
              <div className="flex items-center justify-between gap-2">
                <span className="text-muted-foreground">Model</span>
                <span className="font-mono text-[11px] text-foreground">
                  {activeInfo.model}
                </span>
              </div>
            )}
            {(activeProvider === "ollama" || activeInfo.masked_key) && (
              <div className="flex items-center justify-between gap-2">
                <span className="text-muted-foreground">Credential</span>
                <span className="font-mono text-[11px] text-foreground">
                  {activeProvider === "ollama"
                    ? activeInfo.base_url || "http://localhost:11434"
                    : activeInfo.masked_key}
                </span>
              </div>
            )}
            <div className="flex items-center justify-between gap-2">
              <span className="text-muted-foreground">Status</span>
              <span className="font-medium text-foreground">{statusText}</span>
            </div>
          </div>

          <Separator />

          <form
            onSubmit={(e) => {
              e.preventDefault()
              void handleSave()
            }}
            className="flex flex-col gap-3"
          >
            <FieldGroup className="gap-2.5">
              <Field>
                <FieldLabel htmlFor="settings-provider-select">
                  Switch or update provider
                </FieldLabel>
                <Select
                  items={PROVIDER_ITEMS}
                  value={selectedProvider}
                  onValueChange={(v) => v && setSelectedProvider(v)}
                >
                  <SelectTrigger id="settings-provider-select" className="h-8 w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent alignItemWithTrigger={false}>
                    <SelectGroup>
                      {PROVIDER_ITEMS.map((item) => (
                        <SelectItem key={item.value} value={item.value}>
                          {item.label}
                        </SelectItem>
                      ))}
                    </SelectGroup>
                  </SelectContent>
                </Select>
              </Field>

              {selectedProvider !== "ollama" ? (
                <Field>
                  <FieldLabel htmlFor="settings-api-key">API key</FieldLabel>
                  <PasswordInput
                    id="settings-api-key"
                    value={apiKey}
                    onChange={setApiKey}
                    placeholder={
                      isSameAsActive
                        ? "Leave empty to keep verified key"
                        : `Enter key for ${getProviderDisplayName(selectedProvider)}`
                    }
                  />
                  <FieldDescription className="text-[11px]">
                    {isSameAsActive
                      ? "Enter a new key only if replacing existing credentials."
                      : "New credentials are tested before becoming active."}
                  </FieldDescription>
                </Field>
              ) : (
                <>
                  <Field>
                    <FieldLabel htmlFor="settings-ollama-url">Ollama base URL</FieldLabel>
                    <Input
                      id="settings-ollama-url"
                      value={ollamaUrl}
                      onChange={(e) => setOllamaUrl(e.target.value)}
                      className="h-8 font-mono text-xs"
                    />
                  </Field>
                  <Field>
                    <FieldLabel htmlFor="settings-ollama-model">Model name</FieldLabel>
                    <Input
                      id="settings-ollama-model"
                      value={ollamaModel}
                      onChange={(e) => setOllamaModel(e.target.value)}
                      className="h-8 font-mono text-xs"
                    />
                  </Field>
                </>
              )}
            </FieldGroup>

            {error && (
              <Alert variant="destructive">
                <AlertCircle strokeWidth={1.5} />
                <AlertDescription className="text-xs">{error}</AlertDescription>
              </Alert>
            )}

            {statusMsg && (
              <Alert className="border-[var(--status-ok)]/30 bg-[var(--status-ok-bg)] text-[var(--status-ok)]">
                <CheckCircle2 strokeWidth={1.5} />
                <AlertDescription className="text-xs text-[var(--status-ok)]">
                  {statusMsg}
                </AlertDescription>
              </Alert>
            )}

            <div className="grid grid-cols-2 gap-2">
              <Button
                type="button"
                variant="secondary"
                disabled={isTesting || isSaving}
                onClick={() => void handleTest()}
                className="h-8"
              >
                {isTesting && <Spinner data-icon="inline-start" />}
                {isTesting ? "Testing" : "Test connection"}
              </Button>
              <Button
                type="submit"
                disabled={isTesting || isSaving}
                className="h-8"
              >
                {isSaving && <Spinner data-icon="inline-start" />}
                {isSaving ? "Saving" : "Save & activate"}
              </Button>
            </div>
          </form>

          <Separator />

          <AlertDialog>
            <AlertDialogTrigger
              render={
                <Button
                  type="button"
                  variant="destructive"
                  disabled={isRemoving}
                  className="h-8 w-full"
                />
              }
            >
              <Trash2 data-icon="inline-start" strokeWidth={1.5} />
              Remove provider credentials
            </AlertDialogTrigger>
            <AlertDialogContent size="sm">
              <AlertDialogHeader>
                <AlertDialogTitle>Remove provider credentials</AlertDialogTitle>
                <AlertDialogDescription>
                  Remove stored credentials for {getProviderDisplayName(selectedProvider)}? You will need to activate a provider again to use AI features.
                </AlertDialogDescription>
              </AlertDialogHeader>
              <AlertDialogFooter>
                <AlertDialogCancel>Cancel</AlertDialogCancel>
                <AlertDialogAction
                  variant="destructive"
                  onClick={() => void handleRemove()}
                >
                  Remove
                </AlertDialogAction>
              </AlertDialogFooter>
            </AlertDialogContent>
          </AlertDialog>
        </CardContent>
      </Card>
    </div>
  )
}
