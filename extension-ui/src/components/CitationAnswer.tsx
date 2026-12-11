import { useState } from "react"
import { ArrowUpRight, BookOpen, Globe, Search } from "lucide-react"
import { Badge } from "@/components/ui/badge"
import { Card, CardContent } from "@/components/ui/card"
import { Separator } from "@/components/ui/separator"
import {
  Trace,
  TraceCollapsible,
  TraceCollapsibleContent,
  TraceCollapsibleTrigger,
  TraceDescription,
  TraceIcon,
  TraceLine,
  TraceTitle,
} from "@/components/ui/trace"
import type { RelatedConcept, SourceItem } from "@/lib/api"
import { isSafeHttpUrl } from "@/lib/chrome-helpers"
import { MarkdownWithCitations } from "@/lib/markdown"

interface CitationAnswerProps {
  answer: string
  sources: SourceItem[]
  relatedConcepts: RelatedConcept[]
  isStreaming: boolean
  streamStage?: string
}

function formatReadTime(value?: string): string {
  if (!value) return ""
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return value
  return new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
  }).format(date)
}

export function CitationAnswer({
  answer,
  sources,
  relatedConcepts,
  isStreaming,
  streamStage,
}: CitationAnswerProps) {
  const [highlightedId, setHighlightedId] = useState<number | null>(null)

  const handleCitationJump = (idx: number) => {
    const el = document.getElementById(`source-card-${idx}`)
    if (!el) return
    el.scrollIntoView({ behavior: "smooth", block: "center" })
    setHighlightedId(null)
    requestAnimationFrame(() => {
      setHighlightedId(idx)
    })
    window.setTimeout(() => {
      setHighlightedId((curr) => (curr === idx ? null : curr))
    }, 1700)
  }

  return (
    <Card className="mm-view-enter rounded-xl border bg-card py-0 shadow-sm">
      <CardContent className="flex flex-col gap-3 p-3">
        {(isStreaming || sources.length > 0) && (
          <Trace>
            {isStreaming ? (
              <TraceLine status="running">
                <TraceIcon>
                  <Search strokeWidth={1.5} />
                </TraceIcon>
                <TraceTitle>{streamStage || "Synthesizing answer"}</TraceTitle>
              </TraceLine>
            ) : (
              <TraceCollapsible>
                <TraceCollapsibleTrigger>
                  <TraceLine>
                    <TraceIcon>
                      <BookOpen strokeWidth={1.5} />
                    </TraceIcon>
                    <TraceTitle>Grounded in {sources.length} sources</TraceTitle>
                    <TraceDescription className="font-mono text-[11px]">
                      {sources.filter((s) => s.is_cited).length} cited
                    </TraceDescription>
                  </TraceLine>
                </TraceCollapsibleTrigger>
                <TraceCollapsibleContent>
                  <Trace className="pl-1">
                    {sources.map((src, i) => {
                      const idx = src.source_index || i + 1
                      return (
                        <TraceLine key={`trace-src-${idx}`}>
                          <TraceIcon>
                            <Globe strokeWidth={1.5} />
                          </TraceIcon>
                          <TraceTitle className="text-xs">
                            [{idx}] {src.title || src.domain || "Saved memory"}
                          </TraceTitle>
                        </TraceLine>
                      )
                    })}
                  </Trace>
                </TraceCollapsibleContent>
              </TraceCollapsible>
            )}
          </Trace>
        )}

        {answer && (
          <div className="text-foreground">
            <MarkdownWithCitations
              content={answer}
              onCitationClick={handleCitationJump}
            />
          </div>
        )}

        {sources.length > 0 && (
          <>
            <Separator />
            <div className="flex flex-col gap-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-muted-foreground">
                  Sources
                </span>
                <span className="font-mono text-[11px] tabular-nums text-muted-foreground">
                  {sources.length}
                </span>
              </div>

              <ul className="flex flex-col gap-2">
                {sources.map((source, i) => {
                  const idx = source.source_index || i + 1
                  const safeUrl = isSafeHttpUrl(source.url) ? source.url : null
                  const domain = source.domain || ""
                  const readTime = formatReadTime(source.visited_at)
                  const score = Number.isFinite(Number(source.score))
                    ? Number(source.score).toFixed(2)
                    : ""
                  const metaLine = [domain, readTime, score ? `score ${score}` : ""]
                    .filter(Boolean)
                    .join(" \u00b7 ")

                  const tagLabels = [
                    ...(source.topics || []),
                    ...(source.tags || []),
                  ]
                    .map((t) => t.label || "")
                    .filter(Boolean)
                  const uniqueTags = [...new Set(tagLabels)].slice(0, 6)
                  const isHighlighted = highlightedId === idx

                  return (
                    <li
                      key={`source-${idx}`}
                      id={`source-card-${idx}`}
                      className={`rounded-lg border border-border bg-background/60 p-2.5 transition-colors duration-150 ${
                        source.is_cited ? "border-l-2 border-l-primary" : ""
                      } ${isHighlighted ? "mm-citation-highlight" : ""}`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0 flex-1">
                          <div className="flex items-baseline gap-1.5 text-[12.5px] leading-snug font-medium text-foreground">
                            <span className="shrink-0 font-mono text-[11px] font-medium tabular-nums text-primary">
                              [{idx}]
                            </span>
                            {safeUrl ? (
                              <a
                                href={safeUrl}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="truncate text-foreground hover:text-primary hover:underline"
                              >
                                {source.title || safeUrl}
                              </a>
                            ) : (
                              <span className="truncate">
                                {source.title || "Saved memory"}
                              </span>
                            )}
                          </div>

                          {metaLine && (
                            <div className="mt-1 font-mono text-[11px] tabular-nums text-muted-foreground">
                              {metaLine}
                            </div>
                          )}
                        </div>

                        {safeUrl && (
                          <a
                            href={safeUrl}
                            target="_blank"
                            rel="noopener noreferrer"
                            aria-label="Open article"
                            className="shrink-0 rounded-sm p-1 text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
                          >
                            <ArrowUpRight className="size-3.5" strokeWidth={1.5} />
                          </a>
                        )}
                      </div>

                      {uniqueTags.length > 0 && (
                        <div className="mt-1.5 flex flex-wrap gap-1">
                          {uniqueTags.map((tag) => (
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

                      {source.snippet && (
                        <p className="mt-1.5 line-clamp-3 text-xs leading-relaxed text-muted-foreground">
                          {source.snippet}
                        </p>
                      )}
                    </li>
                  )
                })}
              </ul>
            </div>
          </>
        )}

        {relatedConcepts.length > 0 && (
          <>
            <Separator />
            <div className="flex flex-col gap-1.5">
              <span className="text-xs font-medium text-muted-foreground">
                Related concepts
              </span>
              <div className="flex flex-wrap gap-1.5">
                {relatedConcepts.slice(0, 12).map((concept, idx) => (
                  <span
                    key={`${concept.label || "concept"}-${idx}`}
                    className="inline-flex items-center gap-1.5 rounded-4xl border border-border bg-secondary px-2 py-0.5 text-[11px] text-foreground"
                  >
                    <span className="font-medium">{concept.label || "Concept"}</span>
                    <span className="font-mono text-[10px] tabular-nums text-muted-foreground">
                      {concept.source_count || 0}
                    </span>
                  </span>
                ))}
              </div>
            </div>
          </>
        )}
      </CardContent>
    </Card>
  )
}
