import { useEffect, useRef, useState } from "react"
import {
  AlertCircle,
  CheckCircle2,
  ExternalLink,
  FileText,
  Globe,
  Link2,
  Plus,
  Upload,
  X,
} from "lucide-react"
import { AppHeader } from "@/components/AppHeader"
import { FileAccessAlert } from "@/components/FileAccessAlert"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { Empty, EmptyDescription, EmptyMedia, EmptyTitle } from "@/components/ui/empty"
import { Field, FieldGroup, FieldLabel } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { Progress, ProgressLabel, ProgressValue } from "@/components/ui/progress"
import { Spinner } from "@/components/ui/spinner"
import { Textarea } from "@/components/ui/textarea"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import {
  createSummaryJob,
  fetchJobPdfBlob,
  getSummaryJobStatus,
} from "@/lib/api"
import { getActiveTab, openExtensionPage } from "@/lib/chrome-helpers"
import { pdfService } from "@/lib/pdf-service"
import type { ThemeMode } from "@/lib/theme"

interface SummarySource {
  id: string
  type: "webpage" | "pdf"
  name: string
  url?: string
  file?: File
  fileData?: ArrayBuffer
  pdfRetrieved?: boolean
}

interface SummarizeViewProps {
  theme: ThemeMode
  onToggleTheme: () => void
  onBack: () => void
}

export function SummarizeView({
  theme,
  onToggleTheme,
  onBack,
}: SummarizeViewProps) {
  const [sources, setSources] = useState<SummarySource[]>([])
  const [showUrlInput, setShowUrlInput] = useState(false)
  const [urlsText, setUrlsText] = useState("")
  const [style, setStyle] = useState<"quick" | "detailed" | "notes">("detailed")
  const [length, setLength] = useState<"1000" | "2000" | "3000">("2000")
  const [topic, setTopic] = useState("")

  const [isGenerating, setIsGenerating] = useState(false)
  const [progressPct, setProgressPct] = useState(0)
  const [progressMessage, setProgressMessage] = useState("Starting")
  const [resultMessage, setResultMessage] = useState<string | null>(null)
  const [jobId, setJobId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [showFileAccessHelp, setShowFileAccessHelp] = useState(false)

  const fileInputRef = useRef<HTMLInputElement>(null)
  const pollIntervalRef = useRef<number | null>(null)

  const stopPolling = () => {
    if (pollIntervalRef.current !== null) {
      window.clearInterval(pollIntervalRef.current)
      pollIntervalRef.current = null
    }
  }

  useEffect(() => {
    return () => stopPolling()
  }, [])

  const handleAddCurrentPage = async () => {
    setError(null)
    setShowFileAccessHelp(false)
    try {
      const tab = await getActiveTab()
      if (tab?.url && pdfService.isPdfUrl(tab.url)) {
        try {
          const pdfData = await pdfService.retrievePdfFromActiveTab()
          setSources((prev) => [
            ...prev,
            {
              id: `${Date.now()}-${Math.random()}`,
              type: "pdf",
              name: pdfData.filename,
              url: pdfData.url,
              fileData: pdfData.bytes,
              pdfRetrieved: true,
            },
          ])
          return
        } catch (pdfErr) {
          const msg = pdfErr instanceof Error ? pdfErr.message : String(pdfErr)
          if (
            msg === "FILE_ACCESS_REQUIRED" ||
            msg.includes("file access") ||
            msg.includes("Allow access to file URLs")
          ) {
            setShowFileAccessHelp(true)
          } else {
            setError(msg)
          }
          return
        }
      }

      if (!tab?.url || !tab.url.startsWith("http")) {
        setError("Cannot add current page. Open an http or https webpage.")
        return
      }

      setSources((prev) => [
        ...prev,
        {
          id: `${Date.now()}-${Math.random()}`,
          type: "webpage",
          name: tab.title || "Current page",
          url: tab.url,
        },
      ])
    } catch {
      setError("Cannot add current page.")
    }
  }

  const handleConfirmUrls = () => {
    const urls = urlsText
      .split("\n")
      .map((u) => u.trim())
      .filter((u) => u && (u.startsWith("http://") || u.startsWith("https://")))

    if (urls.length === 0) return

    setSources((prev) => [
      ...prev,
      ...urls.map((url) => ({
        id: `${Date.now()}-${Math.random()}-${url}`,
        type: "webpage" as const,
        name: url,
        url,
      })),
    ])
    setUrlsText("")
    setShowUrlInput(false)
  }

  const handlePdfFiles = (files: FileList | null) => {
    if (!files) return
    const valid = Array.from(files).filter(
      (f) => f.type === "application/pdf" || f.name.toLowerCase().endsWith(".pdf")
    )
    if (valid.length === 0) return
    setSources((prev) => [
      ...prev,
      ...valid.map((file) => ({
        id: `${Date.now()}-${Math.random()}-${file.name}`,
        type: "pdf" as const,
        name: file.name,
        file,
      })),
    ])
  }

  const handleGenerate = async () => {
    if (sources.length === 0 || isGenerating) return
    setError(null)
    setResultMessage(null)
    setIsGenerating(true)
    setProgressPct(15)
    setProgressMessage("Creating job")

    try {
      const urls = sources.filter((s) => s.type === "webpage" && s.url).map((s) => s.url!)
      const pdfFiles = sources.filter((s) => s.type === "pdf")
      const config = {
        summary_style: style,
        topic: topic.trim(),
        max_length: Number.parseInt(length, 10) || 2000,
        urls,
      }

      const formData = new FormData()
      formData.append("request", JSON.stringify(config))
      pdfFiles.forEach((source) => {
        if (source.file) {
          formData.append("files", source.file)
        } else if (source.fileData && source.pdfRetrieved) {
          const blob = new Blob([source.fileData], { type: "application/pdf" })
          formData.append("files", blob, source.name)
        }
      })

      const jobData = await createSummaryJob(formData)
      const createdJobId = jobData.job_id
      setJobId(createdJobId)
      setProgressPct(40)
      setProgressMessage("Processing sources")

      stopPolling()
      const pollStart = Date.now()
      const maxPollMs = 15 * 60 * 1000
      let consecutiveErrors = 0

      pollIntervalRef.current = window.setInterval(async () => {
        if (Date.now() - pollStart > maxPollMs) {
          stopPolling()
          setError("Job polling timed out after 15 minutes.")
          setIsGenerating(false)
          return
        }

        try {
          const status = await getSummaryJobStatus(createdJobId)
          consecutiveErrors = 0
          const pct = Number.isFinite(Number(status.progress))
            ? Math.max(0, Math.min(100, Math.round(Number(status.progress) * 100)))
            : 0
          setProgressPct(pct)
          setProgressMessage(status.message || "Processing")

          if (status.status === "completed") {
            stopPolling()
            setIsGenerating(false)
            setResultMessage(
              `Completed with ${status.sources_summary?.successful || 0} sources`
            )
          } else if (status.status === "failed" || status.status === "expired") {
            stopPolling()
            setIsGenerating(false)
            setError(status.message || "Job failed")
          }
        } catch (err) {
          consecutiveErrors++
          if (consecutiveErrors >= 5) {
            stopPolling()
            setIsGenerating(false)
            setError(
              err instanceof Error
                ? err.message
                : "Lost connection to MemoryMind backend while polling job status."
            )
          }
        }
      }, 1000)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create summary job.")
      setIsGenerating(false)
    }
  }

  const handleViewPdf = async () => {
    if (!jobId) return
    try {
      const blob = await fetchJobPdfBlob(jobId)
      const blobUrl = URL.createObjectURL(blob)
      window.open(blobUrl, "_blank", "noopener,noreferrer")
      window.setTimeout(() => URL.revokeObjectURL(blobUrl), 60000)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to open PDF.")
    }
  }

  return (
    <div className="mm-view-enter flex flex-col gap-3 p-3.5">
      <AppHeader
        title="Summarize"
        theme={theme}
        onToggleTheme={onToggleTheme}
        onBack={() => {
          stopPolling()
          onBack()
        }}
        navSlot={
          <Tooltip>
            <TooltipTrigger
              render={
                <Button
                  type="button"
                  variant="ghost"
                  size="icon-sm"
                  onClick={() => openExtensionPage("research/research.html")}
                  aria-label="Open desktop research workbench"
                />
              }
            >
              <ExternalLink strokeWidth={1.5} />
            </TooltipTrigger>
            <TooltipContent side="bottom">Open full workbench</TooltipContent>
          </Tooltip>
        }
        compact
      />

      {/* Sources Card */}
      <Card className="rounded-xl py-0 shadow-sm">
        <CardContent className="flex flex-col gap-2.5 p-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-muted-foreground">Sources</span>
            <span className="font-mono text-[11px] tabular-nums text-muted-foreground">
              {sources.length}
            </span>
          </div>

          <div className="grid grid-cols-3 gap-1.5">
            <Button
              type="button"
              variant="secondary"
              size="sm"
              onClick={() => void handleAddCurrentPage()}
              className="h-8 px-2 text-[11.5px]"
            >
              <Plus data-icon="inline-start" strokeWidth={1.5} />
              Page
            </Button>
            <Button
              type="button"
              variant="secondary"
              size="sm"
              onClick={() => setShowUrlInput((prev) => !prev)}
              className="h-8 px-2 text-[11.5px]"
            >
              <Link2 data-icon="inline-start" strokeWidth={1.5} />
              URLs
            </Button>
            <Button
              type="button"
              variant="secondary"
              size="sm"
              onClick={() => fileInputRef.current?.click()}
              className="h-8 px-2 text-[11.5px]"
            >
              <Upload data-icon="inline-start" strokeWidth={1.5} />
              PDFs
            </Button>
          </div>

          <input
            ref={fileInputRef}
            type="file"
            accept="application/pdf"
            multiple
            className="hidden"
            onChange={(e) => {
              handlePdfFiles(e.target.files)
              e.target.value = ""
            }}
          />

          {showUrlInput && (
            <div className="flex flex-col gap-1.5 rounded-lg border border-border bg-background p-2">
              <Textarea
                rows={3}
                value={urlsText}
                onChange={(e) => setUrlsText(e.target.value)}
                placeholder="Paste URLs (one per line)"
                className="text-xs"
              />
              <Button
                type="button"
                variant="secondary"
                size="sm"
                onClick={handleConfirmUrls}
                className="h-7 self-end px-2.5 text-xs"
              >
                Add URLs
              </Button>
            </div>
          )}

          {sources.length === 0 ? (
            <Empty className="gap-1.5 border border-dashed border-border p-4">
              <EmptyMedia variant="icon">
                <FileText strokeWidth={1.5} />
              </EmptyMedia>
              <EmptyTitle className="text-xs">No sources added</EmptyTitle>
              <EmptyDescription className="text-[11px]">
                Add the active tab, paste URLs, or upload PDFs.
              </EmptyDescription>
            </Empty>
          ) : (
            <ul className="flex flex-col gap-1.5">
              {sources.map((src) => (
                <li
                  key={src.id}
                  className="flex items-center justify-between gap-2 rounded-lg border border-border bg-background px-2.5 py-1.5"
                >
                  <div className="flex min-w-0 items-center gap-2">
                    {src.type === "pdf" ? (
                      <FileText className="size-3.5 shrink-0 text-muted-foreground" strokeWidth={1.5} />
                    ) : (
                      <Globe className="size-3.5 shrink-0 text-muted-foreground" strokeWidth={1.5} />
                    )}
                    <span className="truncate text-xs font-medium text-foreground">
                      {src.name}
                    </span>
                    <Badge variant="secondary" className="h-4 shrink-0 px-1.5 text-[10px] uppercase">
                      {src.type === "pdf" ? "PDF" : "Web"}
                    </Badge>
                  </div>
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon-xs"
                    aria-label={`Remove ${src.name}`}
                    onClick={() =>
                      setSources((prev) => prev.filter((item) => item.id !== src.id))
                    }
                  >
                    <X strokeWidth={1.5} />
                  </Button>
                </li>
              ))}
            </ul>
          )}
        </CardContent>
      </Card>

      {/* Configuration Card */}
      <Card className="rounded-xl py-0 shadow-sm">
        <CardContent className="flex flex-col gap-2.5 p-3">
          <FieldGroup className="gap-2.5">
            <Field>
              <FieldLabel>Summary style</FieldLabel>
              <ToggleGroup
                value={[style]}
                onValueChange={(vals) => {
                  const next = vals[0] as "quick" | "detailed" | "notes" | undefined
                  if (next) setStyle(next)
                }}
                variant="outline"
                size="sm"
                className="grid w-full grid-cols-3"
              >
                <ToggleGroupItem value="quick">Quick</ToggleGroupItem>
                <ToggleGroupItem value="detailed">Detailed</ToggleGroupItem>
                <ToggleGroupItem value="notes">Notes</ToggleGroupItem>
              </ToggleGroup>
            </Field>

            <Field>
              <FieldLabel>Summary length</FieldLabel>
              <ToggleGroup
                value={[length]}
                onValueChange={(vals) => {
                  const next = vals[0] as "1000" | "2000" | "3000" | undefined
                  if (next) setLength(next)
                }}
                variant="outline"
                size="sm"
                className="grid w-full grid-cols-3"
              >
                <ToggleGroupItem value="1000">Short</ToggleGroupItem>
                <ToggleGroupItem value="2000">Medium</ToggleGroupItem>
                <ToggleGroupItem value="3000">Long</ToggleGroupItem>
              </ToggleGroup>
            </Field>

            <Field>
              <FieldLabel htmlFor="summary-topic">Focus topic (optional)</FieldLabel>
              <Input
                id="summary-topic"
                value={topic}
                onChange={(e) => setTopic(e.target.value)}
                placeholder="Focus on a specific topic..."
                className="h-8 text-xs"
              />
            </Field>
          </FieldGroup>

          <Button
            type="button"
            disabled={sources.length === 0 || isGenerating}
            onClick={() => void handleGenerate()}
            className="h-9 w-full"
          >
            {isGenerating && <Spinner data-icon="inline-start" />}
            {isGenerating ? "Generating summary" : "Generate summary"}
          </Button>
        </CardContent>
      </Card>

      {isGenerating && (
        <Card className="rounded-xl py-0 shadow-sm">
          <CardContent className="p-3">
            <Progress value={progressPct}>
              <ProgressLabel className="text-xs">{progressMessage}</ProgressLabel>
              <ProgressValue className="font-mono text-xs" />
            </Progress>
          </CardContent>
        </Card>
      )}

      {resultMessage && (
        <Card className="rounded-xl py-0 shadow-sm">
          <CardContent className="flex flex-col gap-2.5 p-3">
            <Alert className="border-[var(--status-ok)]/30 bg-[var(--status-ok-bg)] text-[var(--status-ok)]">
              <CheckCircle2 strokeWidth={1.5} />
              <AlertDescription className="text-xs text-[var(--status-ok)]">
                {resultMessage}
              </AlertDescription>
            </Alert>
            <Button type="button" onClick={() => void handleViewPdf()} className="h-8 w-full">
              View PDF
            </Button>
          </CardContent>
        </Card>
      )}

      {showFileAccessHelp && (
        <FileAccessAlert
          compact
          onSelectManualPdf={() => {
            setShowFileAccessHelp(false)
            fileInputRef.current?.click()
          }}
        />
      )}

      {error && (
        <Alert variant="destructive">
          <AlertCircle strokeWidth={1.5} />
          <AlertDescription className="text-xs">{error}</AlertDescription>
        </Alert>
      )}
    </div>
  )
}
