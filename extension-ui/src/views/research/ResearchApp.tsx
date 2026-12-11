import { useEffect, useRef, useState } from "react"
import {
  AlertCircle,
  CheckCircle2,
  Download,
  ExternalLink,
  FileText,
  Globe,
  Link2,
  Plus,
  Trash2,
  Upload,
} from "lucide-react"
import { AppHeader, type ConnectionState } from "@/components/AppHeader"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Empty, EmptyDescription, EmptyMedia, EmptyTitle } from "@/components/ui/empty"
import { Field, FieldGroup, FieldLabel } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { Progress, ProgressLabel, ProgressValue } from "@/components/ui/progress"
import { Separator } from "@/components/ui/separator"
import { Spinner } from "@/components/ui/spinner"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Textarea } from "@/components/ui/textarea"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { TooltipProvider } from "@/components/ui/tooltip"
import {
  checkServerHealth,
  createSummaryJob,
  fetchJobPdfBlob,
  getSummaryJobStatus,
  type JobStatusResponse,
} from "@/lib/api"
import { getActiveTab, isSafeHttpUrl } from "@/lib/chrome-helpers"
import { STORAGE_KEYS } from "@/lib/config"
import { useTheme } from "@/lib/theme"

interface ResearchSource {
  id: string
  type: "webpage" | "current_page" | "uploaded_pdf"
  title: string
  url?: string
  filename?: string
  file?: File
  status: "pending" | "processing" | "ready" | "error"
  error?: string
}

const PIPELINE_STEPS = [
  { key: "extracting", label: "Extracting" },
  { key: "analyzing", label: "Analyzing" },
  { key: "synthesizing", label: "Synthesizing" },
  { key: "generating_pdf", label: "Generating PDF" },
]

export function ResearchApp() {
  const { theme, toggleTheme } = useTheme()

  const [serverOk, setServerOk] = useState<boolean | null>(null)
  const [currentPageTitle, setCurrentPageTitle] = useState("Checking active tab")
  const [sources, setSources] = useState<ResearchSource[]>([])

  const [urlsText, setUrlsText] = useState("")
  const [style, setStyle] = useState<"quick" | "detailed" | "notes">("detailed")
  const [topic, setTopic] = useState("")
  const [maxLength, setMaxLength] = useState("2000")

  const [isDragging, setIsDragging] = useState(false)
  const [currentJobId, setCurrentJobId] = useState<string | null>(null)
  const [isRunning, setIsRunning] = useState(false)
  const [jobStage, setJobStage] = useState("created")
  const [progressPct, setProgressPct] = useState(0)
  const [progressMsg, setProgressMsg] = useState("Starting")
  const [resultMessage, setResultMessage] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const pdfInputRef = useRef<HTMLInputElement>(null)
  const pollIntervalRef = useRef<number | null>(null)

  const stopPolling = () => {
    if (pollIntervalRef.current !== null) {
      window.clearInterval(pollIntervalRef.current)
      pollIntervalRef.current = null
    }
  }

  const startPolling = (jobId: string) => {
    stopPolling()
    let consecutiveErrors = 0
    const pollStartTime = Date.now()
    const maxPollMs = 15 * 60 * 1000

    pollIntervalRef.current = window.setInterval(async () => {
      if (Date.now() - pollStartTime > maxPollMs) {
        stopPolling()
        setIsRunning(false)
        setError("Job polling timed out after 15 minutes.")
        return
      }

      try {
        const status: JobStatusResponse = await getSummaryJobStatus(jobId, 10000)
        consecutiveErrors = 0
        setJobStage(status.status)
        setProgressPct(Math.round((status.progress || 0) * 100))
        setProgressMsg(status.message || "Processing")

        if (status.status === "completed") {
          stopPolling()
          setIsRunning(false)
          setResultMessage(
            `Report completed with ${status.sources_summary?.successful || 0} sources.`
          )
        } else if (status.status === "failed" || status.status === "expired") {
          stopPolling()
          localStorage.removeItem(STORAGE_KEYS.RESEARCH_JOB_ID)
          setIsRunning(false)
          setError(`Job failed: ${status.message || status.error || "Unknown error"}`)
        }
      } catch (err) {
        consecutiveErrors++
        const apiStatus = (err as { status?: number })?.status
        if (apiStatus === 404) {
          stopPolling()
          localStorage.removeItem(STORAGE_KEYS.RESEARCH_JOB_ID)
          setIsRunning(false)
          setError("Job not found. The backend server may have restarted or the job expired.")
        } else if (consecutiveErrors >= 5) {
          stopPolling()
          setIsRunning(false)
          setError(
            `Polling stopped after repeated errors: ${
              err instanceof Error ? err.message : "Network error"
            }`
          )
        }
      }
    }, 1500)
  }

  useEffect(() => {
    void checkServerHealth().then((res) => setServerOk(res.ok))

    void getActiveTab()
      .then((tab) => {
        setCurrentPageTitle(tab?.title || "No active webpage")
      })
      .catch(() => {
        setCurrentPageTitle("Unavailable outside extension")
      })

    const savedJobId = localStorage.getItem(STORAGE_KEYS.RESEARCH_JOB_ID)
    if (savedJobId) {
      void getSummaryJobStatus(savedJobId, 8000)
        .then((status) => {
          setCurrentJobId(savedJobId)
          if (status.status === "completed") {
            setResultMessage(
              `Recovered report with ${status.sources_summary?.successful || 0} sources.`
            )
          } else if (status.status === "failed" || status.status === "expired") {
            localStorage.removeItem(STORAGE_KEYS.RESEARCH_JOB_ID)
            setError(`Previous job ended: ${status.message || status.error || "Failed"}`)
          } else {
            setIsRunning(true)
            setJobStage(status.status)
            setProgressPct(Math.round((status.progress || 0) * 100))
            setProgressMsg(status.message || "Resuming job")
            startPolling(savedJobId)
          }
        })
        .catch(() => {
          localStorage.removeItem(STORAGE_KEYS.RESEARCH_JOB_ID)
        })
    }

    return () => stopPolling()
  }, [])

  const handleAddUrls = () => {
    setError(null)
    const trimmed = urlsText.trim()
    if (!trimmed) {
      setError("Enter at least one URL.")
      return
    }
    const validUrls = trimmed
      .split("\n")
      .map((line) => line.trim())
      .filter((line) => line && isSafeHttpUrl(line))

    if (validUrls.length === 0) {
      setError("No valid http or https URLs found.")
      return
    }

    setSources((prev) => [
      ...prev,
      ...validUrls.map((url) => ({
        id: `${Date.now()}-${Math.random()}-${url}`,
        type: "webpage" as const,
        title: url,
        url,
        status: "pending" as const,
      })),
    ])
    setUrlsText("")
  }

  const handleAddCurrentPage = async () => {
    setError(null)
    try {
      const tab = await getActiveTab()
      if (!tab?.url || !isSafeHttpUrl(tab.url)) {
        setError("Cannot add current page. Open a normal http or https webpage.")
        return
      }
      setSources((prev) => [
        ...prev,
        {
          id: `${Date.now()}-${Math.random()}`,
          type: "current_page",
          title: tab.title || "Current page",
          url: tab.url,
          status: "pending",
        },
      ])
    } catch (err) {
      setError(`Cannot add current page: ${err instanceof Error ? err.message : "Error"}`)
    }
  }

  const handleAddPdfFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return
    const valid = Array.from(files).filter(
      (f) => f.type === "application/pdf" || f.name.toLowerCase().endsWith(".pdf")
    )
    if (valid.length === 0) {
      setError("Select valid PDF files.")
      return
    }
    setError(null)
    setSources((prev) => [
      ...prev,
      ...valid.map((file) => ({
        id: `${Date.now()}-${Math.random()}-${file.name}`,
        type: "uploaded_pdf" as const,
        title: file.name,
        filename: file.name,
        file,
        status: "pending" as const,
      })),
    ])
  }

  const handleGenerateReport = async () => {
    if (sources.length === 0 || isRunning) return
    setError(null)
    setResultMessage(null)
    setIsRunning(true)
    setJobStage("created")
    setProgressPct(10)
    setProgressMsg("Creating job")

    try {
      const config = {
        summary_style: style,
        topic: topic.trim(),
        max_length: Number.parseInt(maxLength, 10) || 2000,
        urls: sources
          .filter((s) => (s.type === "webpage" || s.type === "current_page") && s.url)
          .map((s) => s.url!),
      }
      const pdfSources = sources.filter((s) => s.type === "uploaded_pdf")
      const formData = new FormData()
      formData.append("request", JSON.stringify(config))
      pdfSources.forEach((s) => {
        if (s.file) formData.append("files", s.file)
      })

      const jobResp = await createSummaryJob(formData, 60000)
      setCurrentJobId(jobResp.job_id)
      localStorage.setItem(STORAGE_KEYS.RESEARCH_JOB_ID, jobResp.job_id)
      startPolling(jobResp.job_id)
    } catch (err) {
      setError(
        `Failed to create job: ${err instanceof Error ? err.message : "Unknown error"}`
      )
      setIsRunning(false)
    }
  }

  const handleOpenPdf = async () => {
    if (!currentJobId) return
    try {
      const blob = await fetchJobPdfBlob(currentJobId)
      const blobUrl = URL.createObjectURL(blob)
      window.open(blobUrl, "_blank", "noopener,noreferrer")
      window.setTimeout(() => URL.revokeObjectURL(blobUrl), 60000)
    } catch (err) {
      setError(`Failed to open PDF: ${err instanceof Error ? err.message : "Error"}`)
    }
  }

  const handleDownloadPdf = async () => {
    if (!currentJobId) return
    try {
      const blob = await fetchJobPdfBlob(currentJobId)
      const blobUrl = URL.createObjectURL(blob)
      const link = document.createElement("a")
      link.href = blobUrl
      link.download = `research-report-${currentJobId}.pdf`
      document.body.appendChild(link)
      link.click()
      document.body.removeChild(link)
      window.setTimeout(() => URL.revokeObjectURL(blobUrl), 10000)
    } catch (err) {
      setError(`Failed to download PDF: ${err instanceof Error ? err.message : "Error"}`)
    }
  }

  const headerState: ConnectionState =
    serverOk === false ? "offline" : serverOk === true ? "active" : "unconfigured"
  const headerLabel =
    serverOk === false ? "Backend offline" : serverOk === true ? "Backend ready" : "Checking"

  return (
    <TooltipProvider>
      <div className="min-h-screen bg-background text-foreground">
        <AppHeader
          title="MemoryMind"
          status={headerState}
          statusLabel={headerLabel}
          theme={theme}
          onToggleTheme={toggleTheme}
          navSlot={
            <nav className="flex items-center gap-1 rounded-lg border border-border bg-secondary/60 p-0.5">
              <Button variant="secondary" size="sm" className="h-7 bg-card shadow-xs">
                Research synthesizer
              </Button>
              <Button
                variant="ghost"
                size="sm"
                className="h-7 text-muted-foreground"
                nativeButton={false}
                render={<a href="../pdfsummarizer/pdf.html" />}
              >
                PDF extractor
              </Button>
            </nav>
          }
        />

        <main className="mx-auto grid max-w-[1200px] grid-cols-1 gap-6 px-4 py-6 sm:px-6 lg:grid-cols-[380px_1fr]">
          {/* Left Rail: Sources & Configuration */}
          <div className="flex flex-col gap-4">
            <Card className="rounded-xl py-0 shadow-sm">
              <CardHeader className="gap-1 p-4 pb-2">
                <CardTitle className="text-[15px] font-medium">Add sources</CardTitle>
                <CardDescription className="text-xs">
                  Combine webpages, your active tab, and PDF documents.
                </CardDescription>
              </CardHeader>
              <CardContent className="flex flex-col gap-4 p-4 pt-2">
                <Tabs defaultValue="urls" className="w-full">
                  <TabsList className="grid w-full grid-cols-3">
                    <TabsTrigger value="urls">URLs</TabsTrigger>
                    <TabsTrigger value="current">Active tab</TabsTrigger>
                    <TabsTrigger value="pdfs">PDFs</TabsTrigger>
                  </TabsList>

                  <TabsContent value="urls" className="flex flex-col gap-2 pt-2">
                    <Textarea
                      rows={4}
                      value={urlsText}
                      onChange={(e) => setUrlsText(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" && e.ctrlKey) {
                          e.preventDefault()
                          handleAddUrls()
                        }
                      }}
                      placeholder="Paste URLs (one per line)"
                      className="font-mono text-xs"
                    />
                    <Button
                      type="button"
                      variant="secondary"
                      onClick={handleAddUrls}
                      className="h-9 w-full"
                    >
                      <Link2 data-icon="inline-start" strokeWidth={1.5} />
                      Add URLs
                    </Button>
                  </TabsContent>

                  <TabsContent value="current" className="flex flex-col gap-3 pt-2">
                    <div className="rounded-lg border border-border bg-secondary/50 p-3">
                      <span className="text-[11px] font-medium text-muted-foreground">
                        Current page
                      </span>
                      <p className="mt-1 truncate text-xs font-medium text-foreground">
                        {currentPageTitle}
                      </p>
                    </div>
                    <Button
                      type="button"
                      variant="secondary"
                      onClick={() => void handleAddCurrentPage()}
                      className="h-9 w-full"
                    >
                      <Plus data-icon="inline-start" strokeWidth={1.5} />
                      Add current page
                    </Button>
                  </TabsContent>

                  <TabsContent value="pdfs" className="flex flex-col gap-2 pt-2">
                    <div
                      role="button"
                      tabIndex={0}
                      onClick={() => pdfInputRef.current?.click()}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault()
                          pdfInputRef.current?.click()
                        }
                      }}
                      onDragOver={(e) => {
                        e.preventDefault()
                        setIsDragging(true)
                      }}
                      onDragLeave={() => setIsDragging(false)}
                      onDrop={(e) => {
                        e.preventDefault()
                        setIsDragging(false)
                        handleAddPdfFiles(e.dataTransfer.files)
                      }}
                      className={`flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border border-dashed p-5 text-center transition-colors ${
                        isDragging
                          ? "border-primary bg-accent"
                          : "border-input bg-background hover:border-primary/60 hover:bg-secondary/40"
                      }`}
                    >
                      <Upload className="size-5 text-muted-foreground" strokeWidth={1.5} />
                      <div className="text-xs font-medium text-foreground">
                        Drop PDF files or click to browse
                      </div>
                      <span className="text-[11px] text-muted-foreground">
                        Supports multiple documents
                      </span>
                    </div>
                    <input
                      ref={pdfInputRef}
                      type="file"
                      accept="application/pdf"
                      multiple
                      className="hidden"
                      onChange={(e) => {
                        handleAddPdfFiles(e.target.files)
                        e.target.value = ""
                      }}
                    />
                  </TabsContent>
                </Tabs>

                <Separator />

                <FieldGroup className="gap-3">
                  <Field>
                    <FieldLabel>Summary style</FieldLabel>
                    <ToggleGroup
                      value={[style]}
                      onValueChange={(vals) => {
                        const next = vals[0] as "quick" | "detailed" | "notes" | undefined
                        if (next) setStyle(next)
                      }}
                      variant="outline"
                      className="grid w-full grid-cols-3"
                    >
                      <ToggleGroupItem value="quick">Quick</ToggleGroupItem>
                      <ToggleGroupItem value="detailed">Detailed</ToggleGroupItem>
                      <ToggleGroupItem value="notes">Notes</ToggleGroupItem>
                    </ToggleGroup>
                  </Field>

                  <Field>
                    <FieldLabel htmlFor="topic-input">Topic or focus (optional)</FieldLabel>
                    <Input
                      id="topic-input"
                      value={topic}
                      onChange={(e) => setTopic(e.target.value)}
                      placeholder="Machine learning in healthcare"
                      className="h-9"
                    />
                  </Field>

                  <Field>
                    <FieldLabel htmlFor="max-length-input">
                      Maximum length (words)
                    </FieldLabel>
                    <Input
                      id="max-length-input"
                      type="number"
                      min={500}
                      max={5000}
                      value={maxLength}
                      onChange={(e) => setMaxLength(e.target.value)}
                      className="h-9 font-mono tabular-nums"
                    />
                  </Field>
                </FieldGroup>

                <Button
                  type="button"
                  disabled={sources.length === 0 || isRunning}
                  onClick={() => void handleGenerateReport()}
                  className="h-9 w-full"
                >
                  {isRunning && <Spinner data-icon="inline-start" />}
                  {isRunning ? "Generating report" : "Generate report"}
                </Button>
              </CardContent>
            </Card>
          </div>

          {/* Right Stage: Source Queue, Progress, Results */}
          <div className="flex flex-col gap-4">
            {error && (
              <Alert variant="destructive">
                <AlertCircle strokeWidth={1.5} />
                <AlertTitle>Synthesis error</AlertTitle>
                <AlertDescription>{error}</AlertDescription>
              </Alert>
            )}

            {isRunning && (
              <Card className="rounded-xl py-0 shadow-sm">
                <CardHeader className="gap-1 p-4 pb-2">
                  <CardTitle className="text-[15px] font-medium">
                    Synthesis pipeline
                  </CardTitle>
                </CardHeader>
                <CardContent className="flex flex-col gap-3 p-4 pt-1">
                  <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                    {PIPELINE_STEPS.map((step, index) => {
                      const activeIdx = PIPELINE_STEPS.findIndex((s) => s.key === jobStage)
                      const isDone = activeIdx > index
                      const isCurrent = activeIdx === index
                      return (
                        <div
                          key={step.key}
                          className={`rounded-lg border px-2.5 py-2 text-xs ${
                            isCurrent
                              ? "border-primary bg-[var(--citation-bg)] font-medium text-[var(--citation-fg)]"
                              : isDone
                                ? "border-[var(--status-ok)]/30 bg-[var(--status-ok-bg)] text-[var(--status-ok)]"
                                : "border-border bg-secondary/40 text-muted-foreground"
                          }`}
                        >
                          <span className="font-mono text-[10px] tabular-nums">
                            0{index + 1}
                          </span>
                          <div className="mt-0.5 truncate">{step.label}</div>
                        </div>
                      )
                    })}
                  </div>

                  <Progress value={progressPct}>
                    <ProgressLabel className="text-xs">{progressMsg}</ProgressLabel>
                    <ProgressValue className="font-mono text-xs" />
                  </Progress>
                </CardContent>
              </Card>
            )}

            {resultMessage && (
              <Card className="rounded-xl py-0 shadow-sm">
                <CardContent className="flex flex-col gap-3 p-4 sm:flex-row sm:items-center sm:justify-between">
                  <div className="flex items-center gap-2.5">
                    <CheckCircle2
                      className="size-5 shrink-0 text-[var(--status-ok)]"
                      strokeWidth={1.5}
                    />
                    <div>
                      <div className="text-sm font-medium text-foreground">
                        Report ready
                      </div>
                      <p className="text-xs text-muted-foreground">{resultMessage}</p>
                    </div>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    <Button type="button" onClick={() => void handleOpenPdf()} className="h-9">
                      <ExternalLink data-icon="inline-start" strokeWidth={1.5} />
                      Open PDF
                    </Button>
                    <Button
                      type="button"
                      variant="secondary"
                      onClick={() => void handleDownloadPdf()}
                      className="h-9"
                    >
                      <Download data-icon="inline-start" strokeWidth={1.5} />
                      Download PDF
                    </Button>
                  </div>
                </CardContent>
              </Card>
            )}

            <Card className="rounded-xl py-0 shadow-sm">
              <CardHeader className="flex-row items-center justify-between gap-2 p-4 pb-2">
                <div>
                  <CardTitle className="text-[15px] font-medium">Source queue</CardTitle>
                  <CardDescription className="text-xs">
                    Documents and webpages queued for synthesis.
                  </CardDescription>
                </div>
                <Badge variant="secondary" className="font-mono tabular-nums">
                  {sources.length}
                </Badge>
              </CardHeader>
              <CardContent className="p-4 pt-2">
                {sources.length === 0 ? (
                  <Empty className="border border-dashed border-border p-8">
                    <EmptyMedia variant="icon">
                      <FileText strokeWidth={1.5} />
                    </EmptyMedia>
                    <EmptyTitle>No sources queued</EmptyTitle>
                    <EmptyDescription>
                      Add URLs, your active browser tab, or upload PDFs from the left panel to synthesize a cited PDF report.
                    </EmptyDescription>
                  </Empty>
                ) : (
                  <ul className="flex flex-col gap-2">
                    {sources.map((src) => (
                      <li
                        key={src.id}
                        className="flex items-start justify-between gap-3 rounded-lg border border-border bg-background/60 p-3"
                      >
                        <div className="flex min-w-0 items-start gap-2.5">
                          <div className="mt-0.5 rounded-md bg-secondary p-1.5 text-muted-foreground">
                            {src.type === "uploaded_pdf" ? (
                              <FileText className="size-4" strokeWidth={1.5} />
                            ) : (
                              <Globe className="size-4" strokeWidth={1.5} />
                            )}
                          </div>
                          <div className="min-w-0">
                            <div className="truncate text-sm font-medium text-foreground">
                              {src.title}
                            </div>
                            {(src.url || src.filename) && (
                              <div className="mt-0.5 truncate font-mono text-xs text-muted-foreground">
                                {src.url || src.filename}
                              </div>
                            )}
                          </div>
                        </div>

                        <Button
                          type="button"
                          variant="ghost"
                          size="icon-sm"
                          aria-label={`Remove ${src.title}`}
                          onClick={() =>
                            setSources((prev) => prev.filter((item) => item.id !== src.id))
                          }
                        >
                          <Trash2 strokeWidth={1.5} />
                        </Button>
                      </li>
                    ))}
                  </ul>
                )}
              </CardContent>
            </Card>
          </div>
        </main>
      </div>
    </TooltipProvider>
  )
}
