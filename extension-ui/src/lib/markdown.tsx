import type { ReactNode } from "react"

interface MarkdownProps {
  content: string
  onCitationClick?: (sourceIndex: number) => void
}

function renderInlineTokens(
  text: string,
  onCitationClick?: (sourceIndex: number) => void
): ReactNode[] {
  // Normalize backslash-escaped markdown punctuation
  const normalized = text.replace(/\\([*_`#])/g, "$1")
  const tokenRegex = /(`[^`]+`|\*\*[^*]+\*\*|__[^_]+__|\*[^*]+\*|_[^_]+_|\[\d+\])/g
  const parts: ReactNode[] = []
  let lastIndex = 0
  let match: RegExpExecArray | null

  while ((match = tokenRegex.exec(normalized)) !== null) {
    if (match.index > lastIndex) {
      parts.push(normalized.slice(lastIndex, match.index))
    }

    const token = match[0]
    const key = `${match.index}-${token}`

    if (token.startsWith("`") && token.endsWith("`")) {
      parts.push(
        <code
          key={key}
          className="rounded-sm bg-muted px-1 py-0.5 font-mono text-[12px] text-foreground"
        >
          {token.slice(1, -1)}
        </code>
      )
    } else if (
      (token.startsWith("**") && token.endsWith("**")) ||
      (token.startsWith("__") && token.endsWith("__"))
    ) {
      parts.push(
        <strong key={key} className="font-semibold text-foreground">
          {token.slice(2, -2)}
        </strong>
      )
    } else if (
      (token.startsWith("*") && token.endsWith("*")) ||
      (token.startsWith("_") && token.endsWith("_"))
    ) {
      parts.push(
        <span key={key} className="font-medium text-foreground">
          {token.slice(1, -1)}
        </span>
      )
    } else if (/^\[\d+\]$/.test(token)) {
      const idx = Number.parseInt(token.slice(1, -1), 10)
      parts.push(
        <button
          key={key}
          type="button"
          onClick={() => onCitationClick?.(idx)}
          title={`Jump to source [${idx}]`}
          className="mx-0.5 inline-flex items-center rounded-sm border border-[var(--citation-border)] bg-[var(--citation-bg)] px-1 py-px align-baseline font-mono text-[11px] font-medium tabular-nums text-[var(--citation-fg)] transition-colors duration-150 hover:border-primary hover:bg-primary hover:text-primary-foreground focus-visible:outline-2 focus-visible:outline-ring"
        >
          [{idx}]
        </button>
      )
    } else {
      parts.push(token)
    }

    lastIndex = tokenRegex.lastIndex
  }

  if (lastIndex < normalized.length) {
    parts.push(normalized.slice(lastIndex))
  }

  return parts
}

export function MarkdownWithCitations({ content, onCitationClick }: MarkdownProps) {
  if (!content) return null

  const lines = content.split("\n")
  const blocks: ReactNode[] = []
  let bulletBuffer: string[] = []

  const flushBullets = (keyPrefix: string) => {
    if (bulletBuffer.length === 0) return
    blocks.push(
      <ul key={`list-${keyPrefix}`} className="my-2 flex list-disc flex-col gap-1 pl-4 text-foreground">
        {bulletBuffer.map((item, idx) => (
          <li key={`${keyPrefix}-${idx}`} className="leading-relaxed">
            {renderInlineTokens(item, onCitationClick)}
          </li>
        ))}
      </ul>
    )
    bulletBuffer = []
  }

  lines.forEach((rawLine, index) => {
    const trimmed = rawLine.trim()
    const isBullet = /^[-*]\s+/.test(trimmed)

    if (isBullet) {
      bulletBuffer.push(trimmed.replace(/^[-*]\s+/, ""))
    } else {
      flushBullets(String(index))
      if (trimmed) {
        blocks.push(
          <p key={`p-${index}`} className="leading-relaxed text-foreground not-last:mb-2">
            {renderInlineTokens(trimmed, onCitationClick)}
          </p>
        )
      }
    }
  })

  flushBullets("end")

  return <div className="text-[13.5px] leading-relaxed break-words">{blocks}</div>
}
