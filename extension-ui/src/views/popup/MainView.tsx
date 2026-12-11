import { useEffect, useRef, useState } from "react"
import {
  AlertCircle,
  BookmarkPlus,
  Check,
  ChevronRight,
  CornerDownLeft,
  ExternalLink,
  FileText,
  Highlighter,
} from "lucide-react"
import { AppHeader, type ConnectionState } from "@/components/AppHeader"
import { CitationAnswer } from "@/components/CitationAnswer"
import { FileAccessAlert } from "@/components/FileAccessAlert"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { Kbd } from "@/components/ui/kbd"
import { Spinner } from "@/components/ui/spinner"
import { Textarea } from "@/components/ui/textarea"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import {
  askQuestion,
  askQuestionStream,
  getDocumentTags,
  getTagsForUrl,
  isExtensionRuntime,
  OfflineError,
  rememberMemory,
  rememberPdfFormData,
  rememberWebpage,
  type AskResponse,
} from "@/lib/api"
import {
  extractTagLabels,
  getActiveTab,
  getCurrentPageHTML,
  getSelectionFromActiveTab,
  isSafeHttpUrl,
  openExtensionPage,
} from "@/lib/chrome-helpers"
import { pdfService } from "@/lib/pdf-service"
import type { ThemeMode } from "@/lib/theme"
import { PREVIEW_ASK_RESPONSE, PREVIEW_SAVED_TAGS } from "./preview-data"

interface MainViewProps {
  theme: ThemeMode
  onToggleTheme: () => void
  connectionState: ConnectionState
  connectionLabel: string
  initialError?: string | null
  previewWithAnswer?: boolean
  onOpenSettings: () => void
  onOpenSummarize: () => void
}

export function MainView({
  theme,
  onToggleTheme,
  connectionState,
  connectionLabel,
  initialError = null,
  previewWithAnswer = false,
  onOpenSettings,
  onOpenSummarize,
}: MainViewProps) {
  const [question, setQuestion] = useState(
    previewWithAnswer ? "How does MemoryMind rank and cite retrieved passages?" : ""
  )
  const [isBusy, setIsBusy] = useState(false)
  const [busyAction, setBusyAction] = useState<"ask" | "selection" | "page" | null>(null)
  const [streamStage, setStreamStage] = useState("Searching memories")
  const [isStreaming, setIsStreaming] = useState(false)

  const [answerData, setAnswerData] = useState<AskResponse | null>(
    previewWithAnswer ? PREVIEW_ASK_RESPONSE : null
  )
  const [error, setError] = useState<string | null>(initialError)

  const [rememberMsg, setRememberMsg] = useState<string | null>(
    previewWithAnswer ? "Page saved" : null
  )
  const [rememberOk, setRememberOk] = useState(previewWithAnswer)
  const [savedTags, setSavedTags] = useState<string[]>(
    previewWithAnswer ? PREVIEW_SAVED_TAGS : []
  )
  const [showFileAccessHelp, setShowFileAccessHelp] = useState(false)

  const pollSessionRef = useRef(0)

  const pollForTags = async (
    documentId: string | undefined,
    prefix: string,
    url: string | null,
    maxAttempts = 20
  ) => {
    const session = ++pollSessionRef.current
    for (let attempt = 1; attempt <= maxAttempts; attempt++) {
      await new Promise((resolve) => window.setTimeout(resolve, 1500))
      if (session !== pollSessionRef.current) return
      try {
        let res = documentId ? await getDocumentTags(documentId) : null
        if ((!res || !res.tags || res.tags.length === 0) && url) {
          res = await getTagsForUrl(url)
        }
        if (res && res.tags && res.tags.length > 0) {
          const labels = extractTagLabels(res.tags, res.topics)
          if (labels.length > 0) {
            setRememberMsg(prefix)
            setRememberOk(true)
            setSavedTags(labels)
          }
          break
        }
      } catch {
        // Non-blocking best-effort polling
      }
    }
  }

  useEffect(() => {
    if (!isExtensionRuntime() || previewWithAnswer) return

    let cancelled = false
    const checkStatus = async () => {
      try {
        const tab = await getActiveTab()
        if (!tab?.url || !isSafeHttpUrl(tab.url)) return
        const res = await getTagsForUrl(tab.url)
        if (cancelled || !res?.saved) return

        const labels = extractTagLabels(res.tags, res.topics)
        setRememberMsg("Page saved")
        setRememberOk(true)
        setSavedTags(labels)

        if (!res.tags || res.tags.length === 0) {
          void pollForTags(res.document_id, "Page saved", tab.url, 20)
        }
      } catch {
        // Non-blocking
      }
    }

    void checkStatus()
    return () => {
      cancelled = true
      pollSessionRef.current += 1
    }
  }, [previewWithAnswer])

  const handleAsk = async () => {
    const trimmed = question.trim()
    if (!trimmed) {
      setError("Type a question first.")
      return
    }
    if (isBusy) return

    setIsBusy(true)
    setBusyAction("ask")
    setError(null)
    setAnswerData({ answer: "", sources: [], related_concepts: [] })
    setIsStreaming(true)
    setStreamStage("Searching memories")

    let accumulated = ""
    let streamStarted = false

    const stageTimer = window.setTimeout(() => {
      if (!streamStarted) {
        setStreamStage("Synthesizing answer")
      }
    }, 750)

    try {
      await askQuestionStream(
        trimmed,
        (token) => {
          streamStarted = true
          accumulated += token
          setAnswerData({ answer: accumulated, sources: [], related_concepts: [] })
        },
        (doneEvent) => {
          const finalAnswer = doneEvent.cleaned_answer || accumulated
          setAnswerData({
            answer: finalAnswer,
            sources: doneEvent.sources || [],
            related_concepts: doneEvent.related_concepts || [],
          })
          setIsStreaming(false)
        }
      )
    } catch {
      try {
        const data = await askQuestion(trimmed)
        setAnswerData(data)
        setIsStreaming(false)
      } catch (fallbackErr) {
        setAnswerData(null)
        setIsStreaming(false)
        setError(
          fallbackErr instanceof OfflineError
            ? fallbackErr.message
            : fallbackErr instanceof Error
              ? fallbackErr.message
              : "Something went wrong."
        )
      }
    } finally {
      window.clearTimeout(stageTimer)
      setIsBusy(false)
      setBusyAction(null)
      setIsStreaming(false)
    }
  }

  const handleRememberSelection = async () => {
    if (isBusy) return
    setIsBusy(true)
    setBusyAction("selection")
    setError(null)
    setShowFileAccessHelp(false)

    try {
      const tab = await getActiveTab()
      if (tab?.url && pdfService.isPdfUrl(tab.url)) {
        setRememberMsg("Retrieving PDF")
        setRememberOk(false)
        setSavedTags([])

        try {
          const pdfData = await pdfService.retrievePdfFromActiveTab()
          setRememberMsg("Saving PDF")
          const blob = new Blob([pdfData.bytes], { type: "application/pdf" })
          const formData = new FormData()
          formData.append("file", blob, pdfData.filename)
          if (pdfData.url && isSafeHttpUrl(pdfData.url)) {
            formData.append("source_url", pdfData.url)
          }
          formData.append("source_title", pdfData.filename)

          await rememberPdfFormData(formData)
          setRememberMsg("PDF saved")
          setRememberOk(true)
        } catch (pdfErr) {
          const msg = pdfErr instanceof Error ? pdfErr.message : String(pdfErr)
          if (
            msg === "FILE_ACCESS_REQUIRED" ||
            msg.includes("file access") ||
            msg.includes("Allow access to file URLs")
          ) {
            setShowFileAccessHelp(true)
            setRememberMsg(null)
          } else {
            setRememberMsg(msg)
            setRememberOk(false)
          }
        }
        return
      }

      setRememberMsg("Reading selection")
      setRememberOk(false)
      setSavedTags([])

      const selection = await getSelectionFromActiveTab()
      if (!selection) {
        setRememberMsg("Select text on the webpage first.")
        setRememberOk(false)
        return
      }

      setRememberMsg("Saving memory")
      const data = await rememberMemory(selection.text, selection.url, selection.title)
      const labels = extractTagLabels(data.tags, data.topics)
      setRememberMsg("Remembered")
      setRememberOk(true)
      setSavedTags(labels)

      if ((!data.tags || data.tags.length === 0) && (data.document_id || selection.url)) {
        void pollForTags(data.document_id, "Remembered", selection.url, 20)
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save selection.")
    } finally {
      setIsBusy(false)
      setBusyAction(null)
    }
  }

  const handleRememberPage = async () => {
    if (isBusy) return
    setIsBusy(true)
    setBusyAction("page")
    setError(null)
    setShowFileAccessHelp(false)
    setRememberMsg("Reading page")
    setRememberOk(false)
    setSavedTags([])

    try {
      const page = await getCurrentPageHTML()
      if (!page?.html) {
        setRememberMsg("No webpage content was available.")
        setRememberOk(false)
        return
      }

      setRememberMsg("Saving page")
      const data = await rememberWebpage(page.url, page.title, page.html)
      const labels = extractTagLabels(data.tags, data.topics)
      setRememberMsg("Page saved")
      setRememberOk(true)
      setSavedTags(labels)

      if ((!data.tags || data.tags.length === 0) && (data.document_id || page.url)) {
        void pollForTags(data.document_id, "Page saved", page.url, 20)
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save page.")
    } finally {
      setIsBusy(false)
      setBusyAction(null)
    }
  }

  return (
    <div className="mm-view-enter flex flex-col gap-3 p-3.5">
      <AppHeader
        title="MemoryMind"
        status={connectionState}
        statusLabel={connectionLabel}
        theme={theme}
        onToggleTheme={onToggleTheme}
        onOpenSettings={onOpenSettings}
        compact
      />

      {/* Primary Hero: Ask Composer */}
      <Card className="rounded-xl py-0 shadow-sm">
        <CardContent className="flex flex-col gap-2 p-3">
          <label htmlFor="question" className="text-xs font-medium text-muted-foreground">
            Ask your memory
          </label>
          <Textarea
            id="question"
            rows={2}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault()
                void handleAsk()
              }
            }}
            placeholder="Why am I learning Python?"
            className="min-h-[60px] resize-none text-[13.5px]"
          />
          <div className="flex items-center justify-between gap-2 pt-0.5">
            <span className="flex items-center gap-1 text-[11px] text-muted-foreground">
              <Kbd>Enter</Kbd>
              <span>to ask</span>
            </span>
            <Button
              id="ask-button"
              type="button"
              size="default"
              disabled={isBusy}
              onClick={() => void handleAsk()}
              className="h-8 px-3"
            >
              {busyAction === "ask" ? (
                <Spinner data-icon="inline-start" />
              ) : (
                <CornerDownLeft data-icon="inline-start" strokeWidth={1.5} />
              )}
              {busyAction === "ask" ? "Asking" : "Ask"}
            </Button>
          </div>
        </CardContent>
      </Card>

      {/* Secondary: Quick Capture Strip */}
      <div className="flex flex-col gap-2">
        <div className="grid grid-cols-2 gap-2">
          <Button
            id="remember-button"
            type="button"
            variant="secondary"
            disabled={isBusy}
            onClick={() => void handleRememberSelection()}
            className="h-8 justify-start px-2.5 text-xs"
          >
            {busyAction === "selection" ? (
              <Spinner data-icon="inline-start" />
            ) : (
              <Highlighter data-icon="inline-start" strokeWidth={1.5} />
            )}
            <span className="truncate">Save selection</span>
          </Button>
          <Button
            id="remember-page-button"
            type="button"
            variant="secondary"
            disabled={isBusy}
            onClick={() => void handleRememberPage()}
            className="h-8 justify-start px-2.5 text-xs"
          >
            {busyAction === "page" ? (
              <Spinner data-icon="inline-start" />
            ) : (
              <BookmarkPlus data-icon="inline-start" strokeWidth={1.5} />
            )}
            <span className="truncate">Save page</span>
          </Button>
        </div>

        {rememberMsg && (
          <div className="flex flex-col gap-1.5 rounded-lg border border-border bg-card px-2.5 py-2">
            <div className="flex items-center gap-1.5 text-xs">
              {rememberOk && (
                <Check
                  className="size-3.5 shrink-0 text-[var(--status-ok)]"
                  strokeWidth={2}
                />
              )}
              <span
                className={
                  rememberOk
                    ? "font-medium text-[var(--status-ok)]"
                    : "text-muted-foreground"
                }
              >
                {rememberMsg}
              </span>
            </div>
            {savedTags.length > 0 && (
              <div className="flex flex-wrap gap-1">
                {savedTags.map((tag) => (
                  <Badge
                    key={tag}
                    variant="secondary"
                    className="h-4 px-1.5 text-[10px] font-normal"
                  >
                    {tag}
                  </Badge>
                ))}
              </div>
            )}
          </div>
        )}

        {showFileAccessHelp && <FileAccessAlert compact />}
      </div>

      {/* Quiet Utility Row: Summarize */}
      <div className="flex items-center gap-1.5">
        <Button
          id="summarize-main-button"
          type="button"
          variant="outline"
          onClick={onOpenSummarize}
          className="h-9 flex-1 justify-between bg-card px-3 text-xs font-medium"
        >
          <span className="flex items-center gap-2 truncate">
            <FileText className="size-4 text-muted-foreground" strokeWidth={1.5} />
            <span className="truncate">Summarize webpages & PDFs</span>
          </span>
          <ChevronRight className="size-4 text-muted-foreground" strokeWidth={1.5} />
        </Button>
        <Tooltip>
          <TooltipTrigger
            render={
              <Button
                type="button"
                variant="outline"
                size="icon-lg"
                onClick={() => openExtensionPage("research/research.html")}
                aria-label="Open desktop research workbench"
                className="bg-card"
              />
            }
          >
            <ExternalLink strokeWidth={1.5} />
          </TooltipTrigger>
          <TooltipContent side="left">Open full workbench</TooltipContent>
        </Tooltip>
      </div>

      {error && (
        <Alert variant="destructive">
          <AlertCircle strokeWidth={1.5} />
          <AlertDescription className="text-xs">{error}</AlertDescription>
        </Alert>
      )}

      {answerData && (
        <CitationAnswer
          answer={answerData.answer}
          sources={answerData.sources}
          relatedConcepts={answerData.related_concepts}
          isStreaming={isStreaming}
          streamStage={streamStage}
        />
      )}
    </div>
  )
}
