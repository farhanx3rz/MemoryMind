import type { TagOrTopic } from "./api"

export function isSafeHttpUrl(url?: string | null): url is string {
  if (!url || typeof url !== "string") return false
  try {
    const parsed = new URL(url)
    return parsed.protocol === "http:" || parsed.protocol === "https:"
  } catch {
    return false
  }
}

export async function getActiveTab(): Promise<chrome.tabs.Tab | null> {
  if (typeof chrome === "undefined" || !chrome.tabs) return null
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true })
  return tab ?? null
}

export async function getSelectionFromActiveTab(): Promise<{
  text: string
  url: string
  title: string
} | null> {
  const tab = await getActiveTab()
  if (!tab?.id) return null

  if (tab.url && !isSafeHttpUrl(tab.url)) {
    throw new Error("Can't save selection on this page. Try a normal http or https webpage.")
  }

  let results: chrome.scripting.InjectionResult<string>[]
  try {
    results = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: () => window.getSelection()?.toString() || "",
    })
  } catch {
    throw new Error("Can't read the selection on this page. Try a normal webpage.")
  }

  const text = (results?.[0]?.result || "").trim()
  if (!text) return null

  return { text, url: tab.url || "", title: tab.title || "" }
}

export async function getCurrentPageHTML(): Promise<{
  html: string
  title: string
  url: string
} | null> {
  const tab = await getActiveTab()
  if (!tab?.id) return null

  if (tab.url && !isSafeHttpUrl(tab.url)) {
    throw new Error("Can't save this page. Try a normal http or https webpage.")
  }

  let results: chrome.scripting.InjectionResult<{
    html: string
    title: string
    url: string
  }>[]

  try {
    results = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: () => {
        const url = location.href
        const title = document.title || ""
        let html = document.documentElement?.outerHTML || ""

        if (html.length > 1500000) {
          try {
            const clone = document.documentElement.cloneNode(true) as HTMLElement
            const elementsToRemove = clone.querySelectorAll(
              "script, style, svg, canvas, iframe, noscript, audio, video"
            )
            elementsToRemove.forEach((el) => el.remove())

            const images = clone.querySelectorAll("img[src^='data:']")
            images.forEach((img) => {
              if ((img.getAttribute("src")?.length || 0) > 500) {
                img.removeAttribute("src")
              }
            })

            const cleanedHtml = clone.outerHTML
            if (cleanedHtml && cleanedHtml.length > 100) {
              html = cleanedHtml
            }
          } catch {
            // Keep original html if clone fails
          }
        }

        return { html, title, url }
      },
    })
  } catch {
    throw new Error("Can't read this page. Try a normal webpage.")
  }

  return results?.[0]?.result || null
}

export function openExtensionSettings(): void {
  if (typeof chrome !== "undefined" && chrome.tabs && chrome.runtime?.id) {
    chrome.tabs.create({ url: `chrome://extensions/?id=${chrome.runtime.id}` })
  }
}

export function openExtensionPage(relativePath: string): void {
  if (typeof chrome !== "undefined" && chrome.tabs && chrome.runtime?.getURL) {
    chrome.tabs.create({ url: chrome.runtime.getURL(relativePath) })
    return
  }
  window.open(`../${relativePath}`, "_blank", "noopener,noreferrer")
}

export function extractTagLabels(
  tags?: (string | TagOrTopic)[],
  topics?: (string | TagOrTopic)[]
): string[] {
  if (tags && tags.length > 0) {
    const labels = tags
      .map((t) => (typeof t === "string" ? t : t?.label || ""))
      .map((l) => l.trim())
      .filter(Boolean)
    const unique = [...new Set(labels)]
    if (unique.length > 0) return unique
  }
  if (topics && topics.length > 0) {
    const meaningful = topics
      .map((t) => (typeof t === "string" ? t : t?.label || ""))
      .map((l) => l.trim())
      .filter((l) => l && l.toLowerCase() !== "other")
    const unique = [...new Set(meaningful)]
    if (unique.length > 0) return unique
  }
  return []
}

export function getProviderDisplayName(providerId?: string): string {
  const map: Record<string, string> = {
    grok: "xAI Grok",
    openai: "OpenAI",
    gemini: "Google Gemini",
    anthropic: "Anthropic Claude",
    ollama: "Ollama (Local)",
    none: "Offline / Echo Mode",
  }
  if (!providerId) return "None"
  return map[providerId] || providerId.toUpperCase()
}

export const PROVIDER_ITEMS = [
  { label: "xAI Grok (Default)", value: "grok" },
  { label: "OpenAI (GPT-4o mini)", value: "openai" },
  { label: "Google Gemini", value: "gemini" },
  { label: "Anthropic Claude", value: "anthropic" },
  { label: "Ollama (Local self-hosted)", value: "ollama" },
]
