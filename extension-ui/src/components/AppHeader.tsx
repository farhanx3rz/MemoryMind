import type { ReactNode } from "react"
import { ArrowLeft, Settings } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import type { ThemeMode } from "@/lib/theme"
import { BrandMark } from "./BrandMark"
import { ThemeToggle } from "./ThemeToggle"

export type ConnectionState = "active" | "offline" | "unconfigured"

interface AppHeaderProps {
  title: string
  subtitle?: string
  status?: ConnectionState
  statusLabel?: string
  theme: ThemeMode
  onToggleTheme: () => void
  onBack?: () => void
  onOpenSettings?: () => void
  navSlot?: ReactNode
  compact?: boolean
}

export function AppHeader({
  title,
  subtitle,
  status,
  statusLabel,
  theme,
  onToggleTheme,
  onBack,
  onOpenSettings,
  navSlot,
  compact = false,
}: AppHeaderProps) {
  const dotClass =
    status === "active"
      ? "bg-[var(--status-ok)]"
      : status === "offline"
        ? "bg-[var(--status-warn)]"
        : "bg-[var(--status-err)]"

  return (
    <header
      className={
        compact
          ? "flex items-center justify-between gap-2 pb-3"
          : "border-b border-border bg-card/70 backdrop-blur-xs"
      }
    >
      <div
        className={
          compact
            ? "flex w-full items-center justify-between gap-2"
            : "mx-auto flex h-14 max-w-[1200px] items-center justify-between gap-4 px-4 sm:px-6"
        }
      >
        <div className="flex min-w-0 items-center gap-2">
          {onBack ? (
            <Button
              variant="ghost"
              size="icon-sm"
              onClick={onBack}
              aria-label="Back"
            >
              <ArrowLeft strokeWidth={1.5} />
            </Button>
          ) : (
            <BrandMark className="size-5 shrink-0 text-primary" />
          )}

          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h1
                className={
                  compact
                    ? "truncate text-[15px] font-medium tracking-tight text-foreground"
                    : "truncate text-base font-medium tracking-tight text-foreground"
                }
              >
                {title}
              </h1>
              {status && (
                <Tooltip>
                  <TooltipTrigger
                    render={
                      <button
                        type="button"
                        className="inline-flex items-center gap-1.5 rounded-4xl border border-border bg-card px-2 py-0.5 text-[11px] font-medium text-muted-foreground"
                        aria-label={statusLabel || status}
                      />
                    }
                  >
                    <span className={`size-1.5 rounded-full ${dotClass}`} />
                    {!compact && <span>{statusLabel || status}</span>}
                  </TooltipTrigger>
                  <TooltipContent side="bottom">
                    {statusLabel || status}
                  </TooltipContent>
                </Tooltip>
              )}
            </div>
            {subtitle && (
              <p className="truncate text-xs text-muted-foreground">{subtitle}</p>
            )}
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-1.5">
          {navSlot}
          <ThemeToggle theme={theme} onToggle={onToggleTheme} />
          {onOpenSettings && (
            <Tooltip>
              <TooltipTrigger
                render={
                  <Button
                    variant="ghost"
                    size="icon-sm"
                    onClick={onOpenSettings}
                    aria-label="Provider settings"
                  />
                }
              >
                <Settings strokeWidth={1.5} />
              </TooltipTrigger>
              <TooltipContent side="bottom">Provider settings</TooltipContent>
            </Tooltip>
          )}
        </div>
      </div>
    </header>
  )
}
