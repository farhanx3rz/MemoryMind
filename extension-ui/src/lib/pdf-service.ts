export interface RetrievedPdf {
  bytes: ArrayBuffer
  filename: string
  url: string
  type: "local" | "remote"
}

export class PDFRetrievalService {
  readonly maxSize = 50 * 1024 * 1024 // 50MB

  isPdfUrl(url?: string): boolean {
    if (!url) return false
    try {
      const parsed = new URL(url)
      if (parsed.pathname.toLowerCase().endsWith(".pdf")) return true
      if (parsed.search.toLowerCase().includes(".pdf")) return true
      if (parsed.pathname.includes("/pdf/")) return true
      if (url.includes("chrome-extension://") && url.includes(".pdf")) return true
      return false
    } catch {
      return false
    }
  }

  isFileUrl(url?: string): boolean {
    if (!url) return false
    try {
      return new URL(url).protocol === "file:"
    } catch {
      return false
    }
  }

  getFilenameFromUrl(url?: string): string {
    if (!url) return "document.pdf"
    try {
      const parsed = new URL(url)
      const filename = parsed.pathname.split("/").pop()
      if (filename && filename.toLowerCase().endsWith(".pdf")) {
        return decodeURIComponent(filename)
      }
      if (this.isFileUrl(url)) {
        const match = url.match(/\/([^/]+\.pdf)(?:\?|#|$)/i)
        if (match) return match[1]
      }
      return "document.pdf"
    } catch {
      return "document.pdf"
    }
  }

  async hasFileAccess(): Promise<boolean> {
    if (typeof chrome === "undefined") return false
    if (chrome.extension && typeof chrome.extension.isAllowedFileSchemeAccess === "function") {
      return new Promise((resolve) => {
        try {
          chrome.extension.isAllowedFileSchemeAccess((isAllowed) => {
            resolve(Boolean(isAllowed))
          })
        } catch {
          resolve(false)
        }
      })
    }
    return false
  }

  async retrievePdfFromActiveTab(): Promise<RetrievedPdf> {
    if (typeof chrome === "undefined" || !chrome.tabs) {
      throw new Error("Chrome APIs not available")
    }

    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true })
    if (!tab) throw new Error("No active tab")

    const url = tab.url
    if (!url) throw new Error("No URL for active tab")
    if (!this.isPdfUrl(url)) throw new Error("Active tab is not a PDF")

    if (url.startsWith("chrome-extension://")) {
      let actualUrl = url
      try {
        const parsed = new URL(url)
        const paramUrl = parsed.searchParams.get("file") || parsed.searchParams.get("src")
        if (paramUrl) {
          actualUrl = paramUrl
        } else if (tab.id) {
          const results = await chrome.scripting.executeScript({
            target: { tabId: tab.id },
            func: () => {
              const embed = document.querySelector<HTMLEmbedElement>('embed[type="application/pdf"]')
              if (embed?.src) return embed.src
              const iframe = document.querySelector<HTMLIFrameElement>('iframe[src*=".pdf"]')
              if (iframe?.src) return iframe.src
              const params = new URLSearchParams(location.search)
              if (params.get("file")) return params.get("file")
              return location.href
            },
          })
          actualUrl = (results?.[0]?.result as string | undefined) || url
        }
      } catch {
        // Keep original URL
      }

      if (this.isFileUrl(actualUrl)) {
        return this.retrieveLocalPdf(actualUrl)
      }
      if (actualUrl.startsWith("http://") || actualUrl.startsWith("https://")) {
        return this.fetchPdf(actualUrl)
      }
      throw new Error("Unsupported URL scheme")
    }

    if (this.isFileUrl(url)) return this.retrieveLocalPdf(url)
    if (url.startsWith("http://") || url.startsWith("https://")) return this.fetchPdf(url)

    throw new Error("Unsupported URL scheme")
  }

  async retrieveLocalPdf(url: string): Promise<RetrievedPdf> {
    const allowed = await this.hasFileAccess()
    if (!allowed) {
      throw new Error("FILE_ACCESS_REQUIRED")
    }

    try {
      let arrayBuffer: ArrayBuffer | null = null
      try {
        const response = await fetch(url)
        if (response.ok || response.status === 0) {
          arrayBuffer = await response.arrayBuffer()
        }
      } catch {
        // Fall back to XHR below
      }

      if (!arrayBuffer || arrayBuffer.byteLength === 0) {
        arrayBuffer = await new Promise<ArrayBuffer>((resolve, reject) => {
          try {
            const xhr = new XMLHttpRequest()
            xhr.open("GET", url, true)
            xhr.responseType = "arraybuffer"
            xhr.onload = () => {
              if (xhr.response && (xhr.response as ArrayBuffer).byteLength > 0) {
                resolve(xhr.response as ArrayBuffer)
              } else {
                reject(new Error("Empty file content"))
              }
            }
            xhr.onerror = () => reject(new Error("Failed to fetch file"))
            xhr.send()
          } catch (xhrErr) {
            reject(xhrErr)
          }
        })
      }

      if (!arrayBuffer || arrayBuffer.byteLength === 0) {
        throw new Error("Could not read PDF file content")
      }
      if (arrayBuffer.byteLength > this.maxSize) {
        throw new Error(`File too large (max ${Math.round(this.maxSize / 1024 / 1024)}MB)`)
      }
      return {
        bytes: arrayBuffer,
        filename: this.getFilenameFromUrl(url),
        url,
        type: "local",
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      throw new Error(
        `Cannot access local PDF. Enable "Allow access to file URLs" in extension settings or upload manually. (${msg})`
      )
    }
  }

  async fetchPdf(url: string): Promise<RetrievedPdf> {
    try {
      const response = await fetch(url, {
        method: "GET",
        headers: { Accept: "application/pdf,*/*" },
      })
      if (!response.ok) {
        throw new Error(`Failed to fetch PDF: ${response.status}`)
      }

      const contentType = response.headers.get("content-type") || ""
      const arrayBuffer = await response.arrayBuffer()

      if (!contentType.includes("pdf") && !url.toLowerCase().endsWith(".pdf")) {
        const bytes = new Uint8Array(arrayBuffer)
        const isPdfMagic =
          bytes[0] === 0x25 && bytes[1] === 0x50 && bytes[2] === 0x44 && bytes[3] === 0x46
        if (!isPdfMagic) {
          throw new Error("URL does not contain a PDF")
        }
      }

      if (arrayBuffer.byteLength > this.maxSize) {
        throw new Error(`File too large (max ${Math.round(this.maxSize / 1024 / 1024)}MB)`)
      }

      return {
        bytes: arrayBuffer,
        filename: this.getFilenameFromUrl(url),
        url,
        type: "remote",
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      throw new Error(`Failed to retrieve PDF: ${msg}`)
    }
  }
}

export const pdfService = new PDFRetrievalService()
