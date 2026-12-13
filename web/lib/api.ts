export const API = process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8000';

export type Region = { page: number; x0: number; top: number; x1: number; bottom: number };
export type Hit = {
  chunk_id: number; document_id: number; company: string; title: string; fiscal_year: number; section: string;
  kind: 'text' | 'table'; content: string; page_start: number; page_end: number; pages_label: string;
  lexical_rank: number | null; vector_rank: number | null; lexical_score: number | null; vector_distance: number | null;
  rrf_score: number; rerank_score: number | null; regions: Region[];
};
export type Passage = Hit & { marker: number; cited: boolean };
export type Mode = 'lexical' | 'vector' | 'hybrid';
export type Filters = { company?: string | null; fiscal_year?: number | null; language?: string | null };
export type AskResponse = {
  answer_id: number | null; question: string; language: string; answer: string; writer: string; grounded: boolean;
  abstained: boolean; problems: string[]; cited_markers: number[]; passages: Passage[];
  timings_ms: { retrieve: number; rerank: number; write: number };
};
export type SearchResponse = Record<Mode, Hit[]>;
export type Doc = {
  id: number; slug: string; company: string; title: string; fiscal_year: number; doc_type: string; language: string;
  page_count: number; chunk_count: number; table_count: number; sha256: string; embedding_model: string; ingested_at: string;
};
export type PageChunk = { id: number; ordinal: number; kind: 'text' | 'table'; section: string; content: string; page_start: number; page_end: number; regions: Region[] };
export type PageView = { page_no: number; width: number; height: number; text: string; chunks: PageChunk[] };
export type DocDetail = Doc & { tables: { chunk_id: number; section: string; page: number; rows: string[][] }[] };
export type RetrievalRow = Record<string, number>;
export type EvalItem = {
  id: string; kind: string; question: string; answer: string; correct: boolean; grounded: boolean; abstained: boolean;
  citation_precision?: number; [rank: `rank_${string}`]: number | null | undefined;
};
export type EvalRun = {
  available: boolean; id?: number; created_at?: string; config?: Record<string, unknown>;
  summary?: {
    questions: number; answerable: number; k: number; retrieval: Record<string, RetrievalRow>;
    'recall@5_by_kind': Record<string, Record<string, number>>;
    answers: { writer: string; accuracy: number; grounded_rate: number; citation_precision: number; abstention_on_unanswerable: number; false_abstention: number };
  };
  items?: EvalItem[];
};
export type Stats = {
  documents: number; pages: number; chunks: number; tables: number; answers: number; ungrounded_answers: number;
  hnsw_index_size: string; gin_index_size: string; pgvector_version: string; embedder: string; writer: string; ef_search: number;
};

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API}${path}`, { ...init, headers: { 'content-type': 'application/json', ...(init?.headers ?? {}) }, cache: 'no-store' });
  if (!res.ok) {
    const body = (await res.json().catch(() => ({}))) as { detail?: unknown };
    throw new Error(typeof body.detail === 'string' ? body.detail : `${res.status} ${res.statusText}`);
  }
  return (await res.json()) as T;
}

export const api = {
  stats: () => call<Stats>('/stats'),
  documents: () => call<Doc[]>('/documents'),
  document: (id: number) => call<DocDetail>(`/documents/${id}`),
  page: (id: number, page: number) => call<PageView>(`/documents/${id}/pages/${page}`),
  ask: (question: string, filters: Filters, mode: Mode, rerank: boolean) =>
    call<AskResponse>('/ask', { method: 'POST', body: JSON.stringify({ question, filters, mode, rerank }) }),
  search: (query: string, filters: Filters) => call<SearchResponse>('/search', { method: 'POST', body: JSON.stringify({ query, filters, limit: 8 }) }),
  evalLatest: () => call<EvalRun>('/eval/latest'),
};

export const pageImage = (documentId: number, page: number) => `${API}/documents/${documentId}/pages/${page}/image.png`;
