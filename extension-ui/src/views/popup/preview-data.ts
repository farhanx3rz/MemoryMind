import type { AskResponse, ProviderStatusResponse } from "@/lib/api"

export type PreviewMode =
  | "loading"
  | "activation"
  | "main"
  | "answer"
  | "settings"
  | "summarize"

export const PREVIEW_PROVIDER_STATUS: ProviderStatusResponse = {
  is_activated: true,
  active_provider: "grok",
  providers: {
    grok: {
      model: "grok-4.7",
      masked_key: "xai-\u2022\u2022\u2022\u2022\u2022\u2022\u2022\u2022th4e",
    },
  },
}

export const PREVIEW_ASK_RESPONSE: AskResponse = {
  answer:
    "MemoryMind combines dense vector cosine similarity (`all-MiniLM-L6-v2`) with SQLite FTS5 lexical search, DistilBERT topic classification, and LLM-extracted concept tags [1]. Final chunk scores fuse all four signals before grouping passages by source and streaming grounded citations [2].",
  sources: [
    {
      source_index: 1,
      is_cited: true,
      title: "Hybrid Vector-Lexical Retrieval in MemoryMind",
      url: "https://docs.memorymind.local/architecture",
      domain: "docs.memorymind.local",
      visited_at: "2026-12-10T10:30:00Z",
      score: 0.91,
      topics: [{ label: "RAG" }, { label: "Databases" }],
      tags: [{ label: "bm25" }, { label: "cosine similarity" }],
      snippet:
        "Combines 55% dense cosine similarity, 20% SQLite FTS5 BM25 keyword search, 10% topic match, and 15% concept tag match.",
    },
    {
      source_index: 2,
      is_cited: true,
      title: "Streaming Citation Synthesis Pipeline",
      url: "https://docs.memorymind.local/synthesis",
      domain: "docs.memorymind.local",
      visited_at: "2026-12-09T15:12:00Z",
      score: 0.84,
      topics: [{ label: "LLM" }],
      tags: [{ label: "sse" }, { label: "citations" }],
      snippet:
        "Server-Sent Events stream incremental tokens followed by a final done payload containing verified source indices.",
    },
    {
      source_index: 3,
      is_cited: false,
      title: "Word-Window Chunking Strategy",
      url: "https://docs.memorymind.local/chunking",
      domain: "docs.memorymind.local",
      visited_at: "2026-12-08T08:00:00Z",
      score: 0.78,
      topics: [{ label: "Indexing" }],
      tags: [{ label: "220-word windows" }],
      snippet:
        "Documents are segmented into 220-word windows with 40-word overlap to preserve cross-boundary context.",
    },
  ],
  related_concepts: [
    { label: "Hybrid RAG", source_count: 3 },
    { label: "ChromaDB", source_count: 2 },
    { label: "SQLite FTS5", source_count: 2 },
    { label: "DistilBERT", source_count: 1 },
  ],
}

export const PREVIEW_SAVED_TAGS = ["RAG", "Databases", "Vector Search"]
