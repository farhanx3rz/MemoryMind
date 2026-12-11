import { useState } from "react"
import { BookOpen, Check, ChevronDown, Info } from "lucide-react"
import { AppHeader } from "@/components/AppHeader"
import { BrandMark } from "@/components/BrandMark"
import { PasswordInput } from "@/components/PasswordInput"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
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
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible"
import { Empty, EmptyDescription, EmptyMedia, EmptyTitle } from "@/components/ui/empty"
import { Field, FieldDescription, FieldGroup, FieldLabel } from "@/components/ui/field"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "@/components/ui/hover-card"
import { Input } from "@/components/ui/input"
import { InputGroup, InputGroupAddon, InputGroupInput } from "@/components/ui/input-group"
import { Kbd } from "@/components/ui/kbd"
import { Label } from "@/components/ui/label"
import { Progress, ProgressLabel, ProgressValue } from "@/components/ui/progress"
import { ScrollArea } from "@/components/ui/scroll-area"
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Separator } from "@/components/ui/separator"
import { Skeleton } from "@/components/ui/skeleton"
import { Spinner } from "@/components/ui/spinner"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Textarea } from "@/components/ui/textarea"
import { Toggle } from "@/components/ui/toggle"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Tooltip, TooltipContent, TooltipTrigger, TooltipProvider } from "@/components/ui/tooltip"
import { Trace, TraceIcon, TraceLine, TraceTitle } from "@/components/ui/trace"
import { PROVIDER_ITEMS } from "@/lib/chrome-helpers"
import { useTheme } from "@/lib/theme"
import { ActivationView } from "@/views/popup/ActivationView"
import { LoadingView } from "@/views/popup/LoadingView"
import { MainView } from "@/views/popup/MainView"
import { type PreviewMode } from "@/views/popup/preview-data"
import { SettingsView } from "@/views/popup/SettingsView"
import { SummarizeView } from "@/views/popup/SummarizeView"

const POPUP_MODES: { id: PreviewMode; label: string }[] = [
  { id: "main", label: "Dashboard" },
  { id: "answer", label: "Cited Answer" },
  { id: "settings", label: "Settings" },
  { id: "summarize", label: "Summarize" },
  { id: "activation", label: "Activation" },
  { id: "loading", label: "Hydration" },
]

export function ShowcaseApp() {
  const { theme, toggleTheme } = useTheme()
  const [popupPreview, setPopupPreview] = useState<PreviewMode>("answer")
  const [provider, setProvider] = useState("grok")
  const [apiKey, setApiKey] = useState("xai-example-token")
  const [styleChoice, setStyleChoice] = useState("detailed")
  const [pinned, setPinned] = useState(false)
  const [openNotes, setOpenNotes] = useState(false)

  return (
    <TooltipProvider>
      <div className="min-h-screen bg-background text-foreground">
        <AppHeader
          title="MemoryMind Design System"
          subtitle="Archival Index \u00b7 base-nova"
          status="active"
          statusLabel="Light & Dark verified"
          theme={theme}
          onToggleTheme={toggleTheme}
          navSlot={
            <nav className="hidden items-center gap-1 sm:flex">
              <Button
                variant="ghost"
                size="sm"
                nativeButton={false}
                render={<a href="./popup/popup.html?preview=answer" />}
              >
                Popup
              </Button>
              <Button
                variant="ghost"
                size="sm"
                nativeButton={false}
                render={<a href="./research/research.html" />}
              >
                Research
              </Button>
              <Button
                variant="ghost"
                size="sm"
                nativeButton={false}
                render={<a href="./pdfsummarizer/pdf.html" />}
              >
                PDF
              </Button>
            </nav>
          }
        />

        <main className="mx-auto flex max-w-[1200px] flex-col gap-8 px-4 py-8 sm:px-6">
          {/* Interactive 380px Popup Stage */}
          <section className="flex flex-col gap-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-lg font-medium tracking-tight">
                  Interactive 380px Popup Preview
                </h2>
                <p className="text-xs text-muted-foreground">
                  Inspect all 5 extension views at exact Chrome MV3 popup width.
                </p>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {POPUP_MODES.map((m) => (
                  <Button
                    key={m.id}
                    type="button"
                    size="sm"
                    variant={popupPreview === m.id ? "default" : "secondary"}
                    onClick={() => setPopupPreview(m.id)}
                  >
                    {m.label}
                  </Button>
                ))}
              </div>
            </div>

            <div className="flex justify-center rounded-2xl border border-border bg-secondary/40 p-6">
              <div className="w-[380px] max-w-full overflow-hidden rounded-xl border border-border bg-background shadow-md">
                {popupPreview === "loading" && <LoadingView />}
                {popupPreview === "activation" && (
                  <ActivationView
                    theme={theme}
                    onToggleTheme={toggleTheme}
                    onActivated={() => setPopupPreview("main")}
                  />
                )}
                {(popupPreview === "main" || popupPreview === "answer") && (
                  <MainView
                    theme={theme}
                    onToggleTheme={toggleTheme}
                    connectionState="active"
                    connectionLabel="xAI Grok \u00b7 Ready"
                    previewWithAnswer={popupPreview === "answer"}
                    onOpenSettings={() => setPopupPreview("settings")}
                    onOpenSummarize={() => setPopupPreview("summarize")}
                  />
                )}
                {popupPreview === "settings" && (
                  <SettingsView
                    theme={theme}
                    onToggleTheme={toggleTheme}
                    onBack={() => setPopupPreview("main")}
                    onDeactivated={() => setPopupPreview("activation")}
                    onProviderUpdated={() => {}}
                  />
                )}
                {popupPreview === "summarize" && (
                  <SummarizeView
                    theme={theme}
                    onToggleTheme={toggleTheme}
                    onBack={() => setPopupPreview("main")}
                  />
                )}
              </div>
            </div>
          </section>

          <Separator />

          {/* Foundations */}
          <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <Card className="rounded-xl">
              <CardHeader>
                <CardTitle>Color Roles & Contrast</CardTitle>
                <CardDescription>
                  Warm archival paper (light) and deep archival graphite (dark).
                </CardDescription>
              </CardHeader>
              <CardContent className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
                <div className="rounded-lg border border-border bg-background p-3">
                  <div className="text-xs font-medium text-foreground">Background</div>
                  <div className="font-mono text-[11px] text-muted-foreground">canvas</div>
                </div>
                <div className="rounded-lg border border-border bg-card p-3">
                  <div className="text-xs font-medium text-card-foreground">Card</div>
                  <div className="font-mono text-[11px] text-muted-foreground">surface</div>
                </div>
                <div className="rounded-lg border border-border bg-secondary p-3">
                  <div className="text-xs font-medium text-secondary-foreground">Secondary</div>
                  <div className="font-mono text-[11px] text-muted-foreground">raised</div>
                </div>
                <div className="rounded-lg bg-primary p-3 text-primary-foreground">
                  <div className="text-xs font-medium">Primary</div>
                  <div className="font-mono text-[11px] opacity-80">archival indigo</div>
                </div>
                <div className="rounded-lg border border-[var(--citation-border)] bg-[var(--citation-bg)] p-3 text-[var(--citation-fg)]">
                  <div className="text-xs font-medium">Citation [1]</div>
                  <div className="font-mono text-[11px]">reference</div>
                </div>
                <div className="rounded-lg bg-destructive p-3 text-destructive-foreground">
                  <div className="text-xs font-medium">Destructive</div>
                  <div className="font-mono text-[11px] opacity-80">danger</div>
                </div>
              </CardContent>
            </Card>

            <Card className="rounded-xl">
              <CardHeader>
                <CardTitle>Typography & Specimens</CardTitle>
                <CardDescription>
                  Bundled offline via Fontsource for MV3 CSP compliance.
                </CardDescription>
              </CardHeader>
              <CardContent className="flex flex-col gap-3">
                <div className="flex items-center justify-between border-b border-border pb-2">
                  <span className="text-base font-medium">Instrument Sans Variable</span>
                  <span className="font-mono text-xs text-muted-foreground">UI / Body</span>
                </div>
                <div className="flex items-center justify-between border-b border-border pb-2">
                  <span className="font-mono text-sm tabular-nums">[1] 0.91 \u00b7 xai-\u2022\u2022\u2022\u2022th4e</span>
                  <span className="font-mono text-xs text-muted-foreground">JetBrains Mono</span>
                </div>
                <div className="flex items-center gap-3">
                  <BrandMark className="size-6 text-primary" />
                  <span className="text-sm text-muted-foreground">
                    Flat SVG archival mark (single accent, zero gradient)
                  </span>
                </div>
              </CardContent>
            </Card>
          </section>

          {/* Component Coverage Matrix */}
          <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <Card className="rounded-xl">
              <CardHeader>
                <CardTitle>Forms, Inputs & Controls</CardTitle>
                <CardDescription>
                  Base UI Select, PasswordInput, ToggleGroup, Field, Kbd, and AlertDialog.
                </CardDescription>
              </CardHeader>
              <CardContent className="flex flex-col gap-4">
                <FieldGroup>
                  <Field>
                    <Label htmlFor="sc-text">Standard input</Label>
                    <Input id="sc-text" placeholder="Focus topic..." />
                  </Field>
                  <Field>
                    <FieldLabel htmlFor="sc-pass">Password input</FieldLabel>
                    <PasswordInput id="sc-pass" value={apiKey} onChange={setApiKey} />
                    <FieldDescription>Includes inline show/hide button.</FieldDescription>
                  </Field>
                  <Field>
                    <FieldLabel htmlFor="sc-group">Input group</FieldLabel>
                    <InputGroup>
                      <InputGroupInput id="sc-group" placeholder="Search memories" />
                      <InputGroupAddon align="inline-end">
                        <Kbd>Enter</Kbd>
                      </InputGroupAddon>
                    </InputGroup>
                  </Field>
                  <Field>
                    <FieldLabel htmlFor="sc-select">Select</FieldLabel>
                    <Select
                      items={PROVIDER_ITEMS}
                      value={provider}
                      onValueChange={(v) => v && setProvider(v)}
                    >
                      <SelectTrigger id="sc-select" className="w-full">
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
                  <Field>
                    <FieldLabel htmlFor="sc-textarea">Textarea</FieldLabel>
                    <Textarea id="sc-textarea" rows={2} placeholder="Enter notes" />
                  </Field>
                </FieldGroup>

                <div className="flex flex-wrap items-center gap-2">
                  <ToggleGroup
                    value={[styleChoice]}
                    onValueChange={(vals) => vals[0] && setStyleChoice(vals[0])}
                    variant="outline"
                    size="sm"
                  >
                    <ToggleGroupItem value="quick">Quick</ToggleGroupItem>
                    <ToggleGroupItem value="detailed">Detailed</ToggleGroupItem>
                    <ToggleGroupItem value="notes">Notes</ToggleGroupItem>
                  </ToggleGroup>
                  <Toggle
                    pressed={pinned}
                    onPressedChange={setPinned}
                    variant="outline"
                    size="sm"
                  >
                    <Check strokeWidth={1.5} />
                    Pin
                  </Toggle>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <Button variant="default">Primary</Button>
                  <Button variant="secondary">Secondary</Button>
                  <Button variant="outline">Outline</Button>
                  <Button variant="ghost">Ghost</Button>
                  <AlertDialog>
                    <AlertDialogTrigger
                      render={<Button variant="destructive">Confirm dialog</Button>}
                    />
                    <AlertDialogContent size="sm">
                      <AlertDialogHeader>
                        <AlertDialogTitle>Confirm action</AlertDialogTitle>
                        <AlertDialogDescription>
                          Replaces blocking window.confirm dialogs.
                        </AlertDialogDescription>
                      </AlertDialogHeader>
                      <AlertDialogFooter>
                        <AlertDialogCancel>Cancel</AlertDialogCancel>
                        <AlertDialogAction variant="destructive">Continue</AlertDialogAction>
                      </AlertDialogFooter>
                    </AlertDialogContent>
                  </AlertDialog>
                </div>
              </CardContent>
            </Card>

            <Card className="rounded-xl">
              <CardHeader>
                <CardTitle>Feedback, Trace, Tabs & Overlays</CardTitle>
                <CardDescription>
                  Progress, Skeleton, Spinner, Trace, Collapsible, HoverCard, ScrollArea, Empty.
                </CardDescription>
              </CardHeader>
              <CardContent className="flex flex-col gap-4">
                <Alert>
                  <Info strokeWidth={1.5} />
                  <AlertTitle>Archival status</AlertTitle>
                  <AlertDescription>
                    Semantic alert replacing raw error banners.
                  </AlertDescription>
                </Alert>

                <Progress value={68}>
                  <ProgressLabel>Synthesizing</ProgressLabel>
                  <ProgressValue className="font-mono text-xs" />
                </Progress>

                <div className="flex items-center gap-3">
                  <Spinner />
                  <Skeleton className="h-5 w-40" />
                  <Badge variant="secondary">3 sources</Badge>
                  <Tooltip>
                    <TooltipTrigger render={<Button variant="outline" size="sm" />}>
                      Tooltip
                    </TooltipTrigger>
                    <TooltipContent>Archival tooltip</TooltipContent>
                  </Tooltip>
                  <HoverCard>
                    <HoverCardTrigger render={<Button variant="outline" size="sm" />}>
                      HoverCard
                    </HoverCardTrigger>
                    <HoverCardContent className="w-56 text-xs">
                      Source preview metadata without leaving the answer.
                    </HoverCardContent>
                  </HoverCard>
                </div>

                <Trace>
                  <TraceLine>
                    <TraceIcon>
                      <BookOpen strokeWidth={1.5} />
                    </TraceIcon>
                    <TraceTitle>Hybrid retrieval complete</TraceTitle>
                  </TraceLine>
                </Trace>

                <Collapsible open={openNotes} onOpenChange={setOpenNotes}>
                  <CollapsibleTrigger
                    render={<Button variant="outline" size="sm" className="w-full justify-between" />}
                  >
                    <span>Collapsible details</span>
                    <ChevronDown className="size-3.5 text-muted-foreground" strokeWidth={1.5} />
                  </CollapsibleTrigger>
                  <CollapsibleContent className="pt-2 text-xs text-muted-foreground">
                    Collapsible content revealed smoothly.
                  </CollapsibleContent>
                </Collapsible>

                <Tabs defaultValue="a">
                  <TabsList>
                    <TabsTrigger value="a">Queue</TabsTrigger>
                    <TabsTrigger value="b">Scroll</TabsTrigger>
                  </TabsList>
                  <TabsContent value="a" className="pt-2">
                    <Empty className="border border-dashed border-border p-4">
                      <EmptyMedia variant="icon">
                        <BookOpen strokeWidth={1.5} />
                      </EmptyMedia>
                      <EmptyTitle className="text-xs">Empty state primitive</EmptyTitle>
                      <EmptyDescription className="text-[11px]">
                        Consistent guidance across extension views.
                      </EmptyDescription>
                    </Empty>
                  </TabsContent>
                  <TabsContent value="b" className="pt-2">
                    <ScrollArea className="h-20 rounded-lg border border-border p-2.5 text-xs text-muted-foreground">
                      ScrollArea container for long source lists and excerpts without layout shift.
                    </ScrollArea>
                  </TabsContent>
                </Tabs>
              </CardContent>
            </Card>
          </section>
        </main>
      </div>
    </TooltipProvider>
  )
}
