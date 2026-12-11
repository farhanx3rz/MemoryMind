import { useState } from "react"
import { AlertCircle, CheckCircle2 } from "lucide-react"
import { AppHeader } from "@/components/AppHeader"
import { PasswordInput } from "@/components/PasswordInput"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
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
import { Spinner } from "@/components/ui/spinner"
import { configureProvider, storageService, type ProviderStatusResponse } from "@/lib/api"
import { PROVIDER_ITEMS } from "@/lib/chrome-helpers"
import { STORAGE_KEYS } from "@/lib/config"
import type { ThemeMode } from "@/lib/theme"

interface ActivationViewProps {
  theme: ThemeMode
  onToggleTheme: () => void
  initialError?: string | null
  onActivated: (status: ProviderStatusResponse) => void
}

export function ActivationView({
  theme,
  onToggleTheme,
  initialError = null,
  onActivated,
}: ActivationViewProps) {
  const [provider, setProvider] = useState("grok")
  const [apiKey, setApiKey] = useState("")
  const [ollamaUrl, setOllamaUrl] = useState("http://localhost:11434")
  const [ollamaModel, setOllamaModel] = useState("llama3.1")
  const [error, setError] = useState<string | null>(initialError)
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [isSubmitting, setIsSubmitting] = useState(false)

  const handleActivate = async () => {
    setError(null)
    setStatusMsg(null)

    if (provider !== "ollama" && !apiKey.trim()) {
      setError("Enter an API key to activate.")
      return
    }

    setIsSubmitting(true)
    try {
      const res = await configureProvider({
        provider,
        apiKey: provider === "ollama" ? null : apiKey.trim(),
        model: provider === "ollama" ? ollamaModel.trim() : null,
        baseUrl: provider === "ollama" ? ollamaUrl.trim() : null,
        testFirst: true,
      })

      await storageService.set(STORAGE_KEYS.ACTIVATED, true)
      await storageService.set(STORAGE_KEYS.CONFIG, res)
      await storageService.set(STORAGE_KEYS.LAST_VERIFIED, Date.now())

      setStatusMsg("Activated. Opening dashboard.")
      window.setTimeout(() => {
        onActivated(res)
      }, 500)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to activate provider.")
      setIsSubmitting(false)
    }
  }

  return (
    <div className="mm-view-enter flex flex-col p-3.5">
      <AppHeader
        title="MemoryMind"
        subtitle="Personal archival memory"
        status="unconfigured"
        statusLabel="Not configured"
        theme={theme}
        onToggleTheme={onToggleTheme}
        compact
      />

      <Card className="rounded-xl py-0 shadow-sm">
        <CardHeader className="gap-1 p-3.5 pb-2">
          <CardTitle className="text-[15px] font-medium">Activate AI provider</CardTitle>
          <CardDescription className="text-xs leading-relaxed">
            Connect an AI provider to classify topics, extract concepts, and synthesize cited answers.
          </CardDescription>
        </CardHeader>
        <CardContent className="p-3.5 pt-1">
          <form
            onSubmit={(e) => {
              e.preventDefault()
              void handleActivate()
            }}
            className="flex flex-col gap-3"
          >
            <FieldGroup className="gap-3">
              <Field>
                <FieldLabel htmlFor="activation-provider-select">AI provider</FieldLabel>
                <Select
                  items={PROVIDER_ITEMS}
                  value={provider}
                  onValueChange={(v) => v && setProvider(v)}
                >
                  <SelectTrigger id="activation-provider-select" className="h-9 w-full">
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

              {provider !== "ollama" ? (
                <Field data-invalid={Boolean(error) || undefined}>
                  <FieldLabel htmlFor="activation-api-key">API key</FieldLabel>
                  <PasswordInput
                    id="activation-api-key"
                    value={apiKey}
                    onChange={setApiKey}
                    placeholder="Enter API key (xai-..., sk-...)"
                    aria-invalid={Boolean(error) || undefined}
                  />
                  <FieldDescription className="text-[11px]">
                    Credentials are stored only on your local FastAPI server.
                  </FieldDescription>
                </Field>
              ) : (
                <>
                  <Field>
                    <FieldLabel htmlFor="activation-ollama-url">Ollama base URL</FieldLabel>
                    <Input
                      id="activation-ollama-url"
                      value={ollamaUrl}
                      onChange={(e) => setOllamaUrl(e.target.value)}
                      className="h-9 font-mono text-xs"
                    />
                  </Field>
                  <Field>
                    <FieldLabel htmlFor="activation-ollama-model">Model name</FieldLabel>
                    <Input
                      id="activation-ollama-model"
                      value={ollamaModel}
                      onChange={(e) => setOllamaModel(e.target.value)}
                      className="h-9 font-mono text-xs"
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

            <Button type="submit" disabled={isSubmitting} className="h-9 w-full">
              {isSubmitting && <Spinner data-icon="inline-start" />}
              {isSubmitting ? "Verifying & activating" : "Activate MemoryMind"}
            </Button>
          </form>
        </CardContent>
      </Card>
    </div>
  )
}
