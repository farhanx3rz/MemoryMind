import { API_AUTH_TOKEN, API_BASE } from "./config"

const OFFLINE_MESSAGE =
  "MemoryMind backend is offline. Start the FastAPI server and try again."

export class OfflineError extends Error {
  constructor(message = OFFLINE_MESSAGE) {
    super(message)
    this.name = "OfflineError"
  }
}

export class ApiError extends Error {
  status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = "ApiError"
    this.status = status
  }
}

export interface TagOrTopic {
  label?: string
}

export interface SourceItem {
  source_index?: number
  is_cited?: boolean
  url?: string
  title?: string
  domain?: string
  visited_at?: string
  score?: number | string
  topics?: TagOrTopic[]
  tags?: TagOrTopic[]
  snippet?: string
}

export interface RelatedConcept {
  label?: string
  source_count?: number
}

export interface AskResponse {
  answer: string
  sources: SourceItem[]
  related_concepts: RelatedConcept[]
}

export interface AskDoneEvent {
  type: "done"
  cleaned_answer?: string
  sources?: SourceItem[]
  related_concepts?: RelatedConcept[]
}

export interface RememberResponse {
  document_id?: string
  tags?: (string | TagOrTopic)[]
  topics?: (string | TagOrTopic)[]
  saved?: boolean
}

export interface ProviderEntry {
  model?: string
  masked_key?: string
  base_url?: string
}

export interface ProviderStatusResponse {
  is_activated?: boolean
  active_provider?: string
  providers?: Record<string, ProviderEntry>
  message?: string
}

export interface JobStatusResponse {
  job_id?: string
  status: string
  progress?: number
  message?: string
  error?: string
  sources_summary?: {
    successful?: number
  }
}

export interface PdfExtractResultItem {
  filename: string
  extracted_pages?: number
  total_pages?: number
  success?: boolean
  error?: string
}

export interface PdfExtractResponse {
  session_id: string
  pdfs?: PdfExtractResultItem[]
}

export interface PdfGenerateResponse {
  download_url: string
  filename?: string
}

export function isExtensionRuntime(): boolean {
  return typeof chrome !== "undefined" && Boolean(chrome.runtime?.id)
}

export function getAuthHeaders(extra: Record<string, string> = {}): Record<string, string> {
  const headers: Record<string, string> = { ...extra }
  if (API_AUTH_TOKEN) {
    headers["X-API-Key"] = API_AUTH_TOKEN
  }
  return headers
}

function readableDetail(payload: unknown, status: number): string {
  const detail = (payload as { detail?: unknown } | null)?.detail
  if (typeof detail === "string" && detail) {
    return detail
  }
  if (Array.isArray(detail) && detail.length > 0) {
    const first = detail[0] as { msg?: string }
    return first?.msg || "That request was not valid."
  }
  if (status === 401) return "Authentication failed. Check your API_AUTH_TOKEN configuration."
  if (status === 403) return "API key activation required. Please activate your provider API key."
  if (status === 408) return "The request timed out while waiting for a response."
  if (status === 413) return "Uploaded file is too large."
  if (status === 422) return "That request was not valid."
  if (status === 429) return "The configured language-model quota or rate limit was reached."
  if (status === 502) return "The language model could not be reached. Check the server logs."
  if (status === 504) return "The language model request timed out. Try asking again."
  if (status >= 500) return "The MemoryMind server had a problem. Check the server logs."
  return "The MemoryMind server rejected that request."
}

async function post<T>(path: string, body: unknown, timeoutMs = 45000): Promise<T> {
  const controller = new AbortController()
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs)

  let response: Response
  try {
    response = await fetch(`${API_BASE}${path}`, {
      method: "POST",
      headers: getAuthHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(body),
      signal: controller.signal,
    })
  } catch (err) {
    if (err instanceof Error && err.name === "AbortError") {
      throw new ApiError(408, "The request timed out while waiting for a response.")
    }
    throw new OfflineError(OFFLINE_MESSAGE)
  } finally {
    clearTimeout(timeoutId)
  }

  const payload = await response.json().catch(() => null)
  if (!response.ok) {
    throw new ApiError(response.status, readableDetail(payload, response.status))
  }
  return payload as T
}

export function rememberMemory(
  text: string,
  sourceUrl?: string | null,
  sourceTitle?: string | null,
  visitedAt = new Date().toISOString()
): Promise<RememberResponse> {
  return post<RememberResponse>("/memory", {
    text,
    source_url: sourceUrl || null,
    source_title: sourceTitle || null,
    visited_at: visitedAt,
  })
}

export function rememberWebpage(
  url: string,
  title: string | null,
  html: string,
  visitedAt = new Date().toISOString()
): Promise<RememberResponse> {
  return post<RememberResponse>("/webpage", {
    url,
    title: title || null,
    html,
    visited_at: visitedAt,
  })
}

export async function rememberPdfFormData(formData: FormData): Promise<RememberResponse> {
  const response = await fetch(`${API_BASE}/memory/pdf`, {
    method: "POST",
    headers: getAuthHeaders(),
    body: formData,
  })
  if (!response.ok) {
    const errPayload = await response.json().catch(() => null)
    const detail =
      typeof errPayload?.detail === "string"
        ? errPayload.detail
        : `Failed to save PDF (${response.status})`
    throw new ApiError(response.status, detail)
  }
  return (await response.json()) as RememberResponse
}

export function askQuestion(question: string): Promise<AskResponse> {
  return post<AskResponse>("/ask", { question })
}

export async function askQuestionStream(
  question: string,
  onToken?: (token: string) => void,
  onDone?: (event: AskDoneEvent) => void,
  timeoutMs = 45000
): Promise<void> {
  const controller = new AbortController()
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs)

  try {
    let response: Response
    try {
      response = await fetch(`${API_BASE}/ask/stream`, {
        method: "POST",
        headers: getAuthHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ question }),
        signal: controller.signal,
      })
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        throw new ApiError(408, "The request timed out while waiting for a response.")
      }
      throw new OfflineError(OFFLINE_MESSAGE)
    }

    if (!response.ok) {
      const payload = await response.json().catch(() => null)
      throw new ApiError(response.status, readableDetail(payload, response.status))
    }

    if (!response.body) {
      throw new ApiError(502, "Streaming response body unavailable.")
    }

    const reader = response.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ""

    try {
      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split("\n")
        buffer = lines.pop() ?? ""

        for (const line of lines) {
          const trimmed = line.trim()
          if (!trimmed) continue
          type StreamEvent =
            | { type: "token"; token?: string }
            | { type: "error"; error?: string }
            | AskDoneEvent
          let event: StreamEvent
          try {
            event = JSON.parse(trimmed) as StreamEvent
          } catch {
            continue
          }
          if (event.type === "error") {
            throw new ApiError(502, event.error || "Stream failed.")
          } else if (event.type === "token" && onToken && typeof event.token === "string") {
            onToken(event.token)
          } else if (event.type === "done" && onDone) {
            onDone(event)
          }
        }
      }

      if (buffer.trim()) {
        try {
          type StreamEndEvent =
            | { type: "error"; error?: string }
            | AskDoneEvent
          const event = JSON.parse(buffer.trim()) as StreamEndEvent
          if (event?.type === "error") {
            throw new ApiError(502, event.error || "Stream failed.")
          } else if (event?.type === "done" && onDone) {
            onDone(event)
          }
        } catch (err) {
          if (err instanceof ApiError) throw err
        }
      }
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        throw new ApiError(408, "The request timed out while streaming a response.")
      }
      throw err
    }
  } finally {
    clearTimeout(timeoutId)
  }
}

export async function getDocumentTags(documentId: string): Promise<RememberResponse> {
  if (!documentId) return { tags: [], topics: [], saved: false }
  try {
    const res = await fetch(`${API_BASE}/memory/${encodeURIComponent(documentId)}/tags`, {
      method: "GET",
      headers: getAuthHeaders(),
    })
    if (!res.ok) return { tags: [], topics: [], saved: false }
    return (await res.json()) as RememberResponse
  } catch {
    return { tags: [], topics: [], saved: false }
  }
}

export async function getTagsForUrl(url: string): Promise<RememberResponse> {
  if (!url) return { tags: [], topics: [], saved: false }
  try {
    const res = await fetch(`${API_BASE}/tags?url=${encodeURIComponent(url)}`, {
      method: "GET",
      headers: getAuthHeaders(),
    })
    if (res.ok) {
      return (await res.json()) as RememberResponse
    }
  } catch {
    // Fall back to /memory/{url}/tags below
  }
  return getDocumentTags(url)
}

export const storageService = {
  async get<T>(key: string, defaultValue: T): Promise<T> {
    if (typeof chrome !== "undefined" && chrome.storage?.local) {
      try {
        const result = await chrome.storage.local.get(key)
        return result[key] !== undefined ? (result[key] as T) : defaultValue
      } catch {
        // Fall back to localStorage
      }
    }
    try {
      const item = localStorage.getItem(key)
      return item !== null ? (JSON.parse(item) as T) : defaultValue
    } catch {
      return defaultValue
    }
  },

  async set(key: string, value: unknown): Promise<void> {
    if (typeof chrome !== "undefined" && chrome.storage?.local) {
      try {
        await chrome.storage.local.set({ [key]: value })
      } catch {
        // Ignore storage write error
      }
    }
    try {
      localStorage.setItem(key, JSON.stringify(value))
    } catch {
      // Ignore fallback storage write error
    }
  },

  async remove(key: string): Promise<void> {
    if (typeof chrome !== "undefined" && chrome.storage?.local) {
      try {
        await chrome.storage.local.remove(key)
      } catch {
        // Ignore storage remove error
      }
    }
    try {
      localStorage.removeItem(key)
    } catch {
      // Ignore fallback storage remove error
    }
  },
}

export async function checkServerHealth(timeoutMs = 3000): Promise<{ ok: boolean }> {
  const controller = new AbortController()
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs)
  try {
    const res = await fetch(`${API_BASE}/health`, { signal: controller.signal })
    if (!res.ok) return { ok: false }
    const data = (await res.json().catch(() => ({}))) as Record<string, unknown>
    return { ok: true, ...data }
  } catch {
    return { ok: false }
  } finally {
    clearTimeout(timeoutId)
  }
}

export async function getProviderStatus(timeoutMs = 4000): Promise<ProviderStatusResponse> {
  const controller = new AbortController()
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs)
  try {
    const res = await fetch(`${API_BASE}/provider/status`, {
      method: "GET",
      headers: getAuthHeaders(),
      signal: controller.signal,
    })
    if (!res.ok) {
      const data = await res.json().catch(() => ({}))
      throw new ApiError(res.status, data.detail || "Failed to retrieve provider status.")
    }
    return (await res.json()) as ProviderStatusResponse
  } catch (error) {
    if (error instanceof Error && error.name === "AbortError") {
      throw new OfflineError("MemoryMind backend request timed out.")
    }
    throw error
  } finally {
    clearTimeout(timeoutId)
  }
}

export async function testProviderConnection({
  provider,
  apiKey = null,
  model = null,
  baseUrl = null,
}: {
  provider: string
  apiKey?: string | null
  model?: string | null
  baseUrl?: string | null
}): Promise<{ message?: string }> {
  const body: Record<string, unknown> = { provider }
  if (apiKey !== null && apiKey !== undefined) body.api_key = apiKey
  if (model !== null && model !== undefined) body.model = model
  if (baseUrl !== null && baseUrl !== undefined) body.base_url = baseUrl

  const res = await fetch(`${API_BASE}/provider/test`, {
    method: "POST",
    headers: getAuthHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(body),
  })
  if (!res.ok) {
    const data = await res.json().catch(() => ({}))
    throw new Error(data.detail || "Connection test failed.")
  }
  return (await res.json()) as { message?: string }
}

export async function configureProvider({
  provider,
  apiKey = null,
  model = null,
  baseUrl = null,
  testFirst = true,
}: {
  provider: string
  apiKey?: string | null
  model?: string | null
  baseUrl?: string | null
  testFirst?: boolean
}): Promise<ProviderStatusResponse> {
  const body: Record<string, unknown> = { provider, test_first: testFirst }
  if (apiKey !== null && apiKey !== undefined) body.api_key = apiKey
  if (model !== null && model !== undefined) body.model = model
  if (baseUrl !== null && baseUrl !== undefined) body.base_url = baseUrl

  const res = await fetch(`${API_BASE}/provider/configure`, {
    method: "POST",
    headers: getAuthHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(body),
  })
  if (!res.ok) {
    const data = await res.json().catch(() => ({}))
    throw new Error(data.detail || "Failed to configure provider.")
  }
  return (await res.json()) as ProviderStatusResponse
}

export async function removeProviderCredentials(provider: string): Promise<ProviderStatusResponse> {
  const res = await fetch(`${API_BASE}/provider/remove`, {
    method: "POST",
    headers: getAuthHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ provider }),
  })
  if (!res.ok) {
    const data = await res.json().catch(() => ({}))
    throw new Error(data.detail || "Failed to remove provider credentials.")
  }
  return (await res.json()) as ProviderStatusResponse
}

export async function createSummaryJob(formData: FormData, timeoutMs = 60000): Promise<{ job_id: string }> {
  const controller = new AbortController()
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs)
  try {
    const res = await fetch(`${API_BASE}/jobs/create`, {
      method: "POST",
      headers: getAuthHeaders(),
      body: formData,
      signal: controller.signal,
    })
    if (!res.ok) {
      const errorText = await res.text().catch(() => "")
      let errorMsg = `Failed to create job (${res.status})`
      try {
        const errorJson = JSON.parse(errorText) as { detail?: unknown }
        if (typeof errorJson.detail === "string") errorMsg = errorJson.detail
        else if (Array.isArray(errorJson.detail)) {
          errorMsg = errorJson.detail
            .map((d) => (typeof d === "object" && d && "msg" in d ? String((d as { msg?: unknown }).msg) : String(d)))
            .join(", ")
        } else if (errorJson.detail && typeof errorJson.detail === "object") {
          errorMsg = JSON.stringify(errorJson.detail)
        }
      } catch {
        if (errorText && errorText.length < 200) errorMsg = errorText
      }
      throw new ApiError(res.status, errorMsg)
    }
    return (await res.json()) as { job_id: string }
  } finally {
    clearTimeout(timeoutId)
  }
}

export async function getSummaryJobStatus(jobId: string, timeoutMs = 10000): Promise<JobStatusResponse> {
  const controller = new AbortController()
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs)
  try {
    const res = await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/status`, {
      headers: getAuthHeaders(),
      signal: controller.signal,
    })
    if (!res.ok) {
      const errPayload = await res.json().catch(() => null)
      const detail =
        typeof errPayload?.detail === "string"
          ? errPayload.detail
          : `Job status check failed (${res.status})`
      throw new ApiError(res.status, detail)
    }
    return (await res.json()) as JobStatusResponse
  } finally {
    clearTimeout(timeoutId)
  }
}

export async function fetchJobPdfBlob(jobId: string): Promise<Blob> {
  const res = await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/pdf`, {
    headers: getAuthHeaders(),
  })
  if (!res.ok) {
    throw new ApiError(res.status, `Failed to load PDF (${res.status})`)
  }
  return res.blob()
}

export async function extractPdfFiles(files: File[], timeoutMs = 900000): Promise<PdfExtractResponse> {
  const controller = new AbortController()
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs)
  try {
    const form = new FormData()
    for (const f of files) form.append("files", f, f.name)
    const res = await fetch(`${API_BASE}/pdf/extract`, {
      method: "POST",
      headers: getAuthHeaders(),
      body: form,
      signal: controller.signal,
    })
    const payload = await res.json().catch(() => null)
    if (!res.ok) throw new ApiError(res.status, readableDetail(payload, res.status))
    return payload as PdfExtractResponse
  } finally {
    clearTimeout(timeoutId)
  }
}

export function synthesizePdfSession(sessionId: string, question: string): Promise<unknown> {
  return post(`/pdf/synthesize/${encodeURIComponent(sessionId)}`, { question }, 900000)
}

export function generatePdfSession(sessionId: string): Promise<PdfGenerateResponse> {
  return post<PdfGenerateResponse>(`/pdf/generate/${encodeURIComponent(sessionId)}`, {}, 900000)
}

export async function downloadPdfByPath(downloadUrl: string): Promise<Blob> {
  const res = await fetch(`${API_BASE}${downloadUrl}`, {
    headers: getAuthHeaders(),
  })
  if (!res.ok) throw new ApiError(res.status, "Failed to download generated PDF report.")
  return res.blob()
}
