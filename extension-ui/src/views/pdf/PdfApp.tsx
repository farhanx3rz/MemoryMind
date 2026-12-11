import { useEffect, useRef, useState } from "react"
import {
  AlertCircle,
  CheckCircle2,
  FileText,
  RotateCcw,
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
import { Spinner } from "@/components/ui/spinner"
import { Textarea } from "@/components/ui/textarea"
import { TooltipProvider } from "@/components/ui/tooltip"
import {
  checkServerHealth,
  downloadPdfByPath,
  extractPdfFiles,
  generatePdfSession,
  synthesizePdfSession,
} from "@/lib/api"
import { useTheme } from "@/lib/theme"

interface SelectedPdfItem {
  file: File
  filename: string
  pages?: number
  totalPages?: number
  ok?: boolean
  error?: string
}

export function PdfApp() {
  const { theme, toggleTheme } = useTheme()

  const [serverOk, setServerOk] = useState<boolean | null>(null)
  const [selectedFiles, setSelectedFiles] = useState<SelectedPdfItem[]>([])
  const [question, setQuestion] = useState("")
  const [sessionId, setSessionId] = useState<string | null>(null)

  const [isDragging, setIsDragging] = useState(false)
  const [isExtracting, setIsExtracting] = useState(false)
  const [isSynthesizing, setIsSynthesizing] = useState(false)
  const [statusMessage, setStatusMessage] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const fileInputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    void checkServerHealth().then((res) => setServerOk(res.ok))
  }, [])

  const handleFilesSelected = (files: FileList | null) => {
    if (!files) return
    const next: SelectedPdfItem[] = []
    for (const f of Array.from(files)) {
      if (f.type !== "application/pdf" && !f.name.toLowerCase().endsWith(".pdf")) continue
      if (selectedFiles.some((x) => x.filename === f.name)) continue
      next.push({ file: f, filename: f.name })
    }
    if (next.length === 0) return

    setSelectedFiles((prev) => [...prev, ...next])
    setSessionId(null)
    setError(null)
    setStatusMessage(null)
  }

  const handleExtract = async () => {
    if (selectedFiles.length === 0) {
      setError("Select at least one PDF.")
      return
    }
    if (!question.trim()) {
      setError("Enter a topic or question.")
      return
    }

    setError(null)
    setStatusMessage("Extracting text from PDFs")
    setIsExtracting(true)

    try {
      const res = await extractPdfFiles(selectedFiles.map((x) => x.file))
      setSessionId(res.session_id)

      const pdfs = res.pdfs || []
      const byName = new Map(pdfs.map((p) => [p.filename, p]))
      setSelectedFiles((prev) =>
        prev.map((sf) => {
          const r = byName.get(sf.filename)
          if (!r) return sf
          return {
            ...sf,
            pages: r.extracted_pages,
            totalPages: r.total_pages,
            ok: r.success,
            error: r.error,
          }
        })
      )

      const allSuccess = pdfs.every((p) => p.success)
      setStatusMessage(
        allSuccess
          ? "Extraction complete. Ready to synthesize."
          : "Extraction completed with partial failures. You can still synthesize if at least one PDF extracted text."
      )
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
      setStatusMessage(null)
    } finally {
      setIsExtracting(false)
    }
  }

  const handleSynthesize = async () => {
    if (!sessionId) {
      setError("No extracted session found. Extract PDFs first.")
      return
    }

    setError(null)
    setStatusMessage("Synthesizing across documents and generating PDF")
    setIsSynthesizing(true)

    try {
      await synthesizePdfSession(sessionId, question.trim())
      const gen = await generatePdfSession(sessionId)
      const blob = await downloadPdfByPath(gen.download_url)
      const blobUrl = URL.createObjectURL(blob)

      const a = document.createElement("a")
      a.href = blobUrl
      a.download = gen.filename || "synthesis-report.pdf"
      document.body.appendChild(a)
      a.click()
      a.remove()
      window.setTimeout(() => URL.revokeObjectURL(blobUrl), 60000)

      setStatusMessage("Output PDF downloaded.")
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
      setStatusMessage(null)
    } finally {
      setIsSynthesizing(false)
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
              <Button
                variant="ghost"
                size="sm"
                className="h-7 text-muted-foreground"
                nativeButton={false}
                render={<a href="../research/research.html" />}
              >
                Research synthesizer
              </Button>
              <Button variant="secondary" size="sm" className="h-7 bg-card shadow-xs">
                PDF extractor
              </Button>
            </nav>
          }
        />

        <main className="mx-auto grid max-w-[1200px] grid-cols-1 gap-6 px-4 py-6 sm:px-6 lg:grid-cols-[380px_1fr]">
          {/* Left Rail */}
          <div className="flex flex-col gap-4">
            <Card className="rounded-xl py-0 shadow-sm">
              <CardHeader className="gap-1 p-4 pb-2">
                <CardTitle className="text-[15px] font-medium">PDF extraction</CardTitle>
                <CardDescription className="text-xs">
                  Extract page-indexed text from multiple PDFs and synthesize a single report.
                </CardDescription>
              </CardHeader>
              <CardContent className="flex flex-col gap-4 p-4 pt-2">
                <div
                  role="button"
                  tabIndex={0}
                  onClick={() => fileInputRef.current?.click()}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault()
                      fileInputRef.current?.click()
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
                    handleFilesSelected(e.dataTransfer.files)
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
                    Select one or more PDF documents
                  </span>
                </div>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="application/pdf"
                  multiple
                  className="hidden"
                  onChange={(e) => {
                    handleFilesSelected(e.target.files)
                    e.target.value = ""
                  }}
                />

                <FieldGroup>
                  <Field>
                    <FieldLabel htmlFor="summary-question">Topic or question</FieldLabel>
                    <Textarea
                      id="summary-question"
                      rows={3}
                      value={question}
                      onChange={(e) => setQuestion(e.target.value)}
                      placeholder="Summarize the arguments and evidence across these PDFs"
                    />
                  </Field>
                </FieldGroup>

                <div className="flex flex-col gap-2">
                  <Button
                    type="button"
                    variant={sessionId ? "secondary" : "default"}
                    disabled={isExtracting || isSynthesizing || selectedFiles.length === 0}
                    onClick={() => void handleExtract()}
                    className="h-9 w-full"
                  >
                    {isExtracting && <Spinner data-icon="inline-start" />}
                    {isExtracting ? "Extracting text" : "1. Extract text"}
                  </Button>
                  <Button
                    type="button"
                    variant={sessionId ? "default" : "secondary"}
                    disabled={!sessionId || isExtracting || isSynthesizing}
                    onClick={() => void handleSynthesize()}
                    className="h-9 w-full"
                  >
                    {isSynthesizing && <Spinner data-icon="inline-start" />}
                    {isSynthesizing
                      ? "Synthesizing & generating PDF"
                      : "2. Synthesize & generate PDF"}
                  </Button>
                  {sessionId && (
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      onClick={() => {
                        setSessionId(null)
                        setStatusMessage(null)
                        setError(null)
                      }}
                      className="h-8 w-full text-xs text-muted-foreground"
                    >
                      <RotateCcw data-icon="inline-start" strokeWidth={1.5} />
                      Reset extraction session
                    </Button>
                  )}
                </div>
              </CardContent>
            </Card>
          </div>

          {/* Right Stage */}
          <div className="flex flex-col gap-4">
            {error && (
              <Alert variant="destructive">
                <AlertCircle strokeWidth={1.5} />
                <AlertTitle>PDF processing error</AlertTitle>
                <AlertDescription>{error}</AlertDescription>
              </Alert>
            )}

            {statusMessage && (
              <Alert className="border-[var(--status-ok)]/30 bg-[var(--status-ok-bg)] text-[var(--status-ok)]">
                <CheckCircle2 strokeWidth={1.5} />
                <AlertDescription className="text-[var(--status-ok)]">
                  {statusMessage}
                </AlertDescription>
              </Alert>
            )}

            <Card className="rounded-xl py-0 shadow-sm">
              <CardHeader className="flex-row items-center justify-between gap-2 p-4 pb-2">
                <div>
                  <CardTitle className="text-[15px] font-medium">PDF documents</CardTitle>
                  <CardDescription className="text-xs">
                    Page extraction status per uploaded document.
                  </CardDescription>
                </div>
                <Badge variant="secondary" className="font-mono tabular-nums">
                  {selectedFiles.length}
                </Badge>
              </CardHeader>
              <CardContent className="p-4 pt-2">
                {selectedFiles.length === 0 ? (
                  <Empty className="border border-dashed border-border p-8">
                    <EmptyMedia variant="icon">
                      <FileText strokeWidth={1.5} />
                    </EmptyMedia>
                    <EmptyTitle>No PDFs selected</EmptyTitle>
                    <EmptyDescription>
                      Upload one or more PDFs on the left to inspect page extraction and generate a synthesized report.
                    </EmptyDescription>
                  </Empty>
                ) : (
                  <ul className="flex flex-col gap-2">
                    {selectedFiles.map((item, idx) => (
                      <li
                        key={item.filename}
                        className="flex items-center justify-between gap-3 rounded-lg border border-border bg-background/60 p-3"
                      >
                        <div className="flex min-w-0 items-center gap-2.5">
                          <div className="rounded-md bg-secondary p-1.5 text-muted-foreground">
                            <FileText className="size-4" strokeWidth={1.5} />
                          </div>
                          <div className="min-w-0">
                            <div className="truncate text-sm font-medium text-foreground">
                              {item.filename}
                            </div>
                            <div className="mt-1 flex items-center gap-1.5">
                              <Badge
                                variant="secondary"
                                className="font-mono text-[11px] tabular-nums"
                              >
                                {item.pages !== undefined
                                  ? `${item.pages}/${item.totalPages} pages`
                                  : "Ready"}
                              </Badge>
                              {item.error && (
                                <span className="text-xs text-destructive">
                                  {item.error}
                                </span>
                              )}
                            </div>
                          </div>
                        </div>

                        <Button
                          type="button"
                          variant="ghost"
                          size="icon-sm"
                          disabled={Boolean(sessionId)}
                          aria-label={`Remove ${item.filename}`}
                          onClick={() => {
                            setSelectedFiles((prev) => prev.filter((_, i) => i !== idx))
                            setSessionId(null)
                            setError(null)
                            setStatusMessage(null)
                          }}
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
