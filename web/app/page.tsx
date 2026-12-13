'use client';

import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  api, pageImage,
  type AskResponse, type Doc, type DocDetail, type EvalRun, type Filters, type Hit, type Mode, type PageView, type Passage,
  type Region, type SearchResponse, type Stats,
} from '../lib/api';

type Tab = 'ask' | 'search' | 'documents' | 'eval';

const EXAMPLES = [
  "Ledgerline'ın 2025 yılı hasılatı ne kadar oldu?",
  "Lodos Perakende'nin tahvil ihracındaki faiz oranı nedir?",
  "What was Harborlight's free cash flow in 2025?",
  'How much did Corvane pay to acquire Vistula Cold Chain?',
  "What is the annual salary of Corvane's chief executive?",
];

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const hue = (id: number) => (id * 47) % 360;

export default function Home() {
  const [tab, setTab] = useState<Tab>('ask');
  const [stats, setStats] = useState<Stats | null>(null);
  const [docs, setDocs] = useState<Doc[]>([]);
  const [error, setError] = useState('');

  useEffect(() => {
    api.stats().then(setStats).catch((e: Error) => setError(e.message));
    api.documents().then(setDocs).catch(() => undefined);
  }, []);

  return (
    <main>
      <header>
        <h1>filings-rag</h1>
        <span className="muted">citation-grounded answers over annual reports and disclosures · hybrid search (PostgreSQL full-text + pgvector, RRF in one SQL query)</span>
        <span className="spacer" />
        {stats && (
          <span className="mono muted">
            {stats.documents} filings · {stats.pages} pages · {stats.chunks} chunks · embedder {stats.embedder} · writer {stats.writer} · pgvector {stats.pgvector_version}
          </span>
        )}
      </header>
      {error && <div className="banner">API not reachable: {error}</div>}
      <nav className="tabs">
        {(['ask', 'search', 'documents', 'eval'] as Tab[]).map((t) => (
          <button key={t} className={`tab ${tab === t ? 'on' : ''}`} onClick={() => setTab(t)}>
            {{ ask: 'Ask', search: 'Search lab', documents: 'Documents', eval: 'Evaluation' }[t]}
          </button>
        ))}
      </nav>
      {tab === 'ask' && <AskTab docs={docs} />}
      {tab === 'search' && <SearchTab docs={docs} />}
      {tab === 'documents' && <DocumentsTab docs={docs} />}
      {tab === 'eval' && <EvalTab />}
    </main>
  );
}

function FilterBar({ docs, filters, onChange }: { docs: Doc[]; filters: Filters; onChange: (f: Filters) => void }) {
  const companies = useMemo(() => [...new Set(docs.map((d) => d.company))].sort(), [docs]);
  const years = useMemo(() => [...new Set(docs.map((d) => d.fiscal_year))].sort(), [docs]);
  return (
    <div className="controls">
      <select aria-label="company" value={filters.company ?? ''} onChange={(e) => onChange({ ...filters, company: e.target.value || null })}>
        <option value="">all companies</option>
        {companies.map((c) => <option key={c}>{c}</option>)}
      </select>
      <select aria-label="year" value={filters.fiscal_year ?? ''} onChange={(e) => onChange({ ...filters, fiscal_year: e.target.value ? Number(e.target.value) : null })}>
        <option value="">all years</option>
        {years.map((y) => <option key={y}>{y}</option>)}
      </select>
    </div>
  );
}

/** A rendered PDF page with highlight boxes; coordinates are PDF points, scaled by the page size. */
function PageCanvas({ documentId, page, boxes, labels }: { documentId: number; page: number; boxes: { region: Region; color: string; label?: string }[]; labels?: boolean }) {
  const [view, setView] = useState<PageView | null>(null);
  useEffect(() => {
    setView(null);
    api.page(documentId, page).then(setView).catch(() => undefined);
  }, [documentId, page]);
  return (
    <div className="pagecanvas">
      <img src={pageImage(documentId, page)} alt={`page ${page}`} />
      {view && boxes.filter((b) => b.region.page === page).map((b, i) => (
        <div
          key={i}
          className="hl"
          style={{
            left: `${(b.region.x0 / view.width) * 100}%`, top: `${(b.region.top / view.height) * 100}%`,
            width: `${((b.region.x1 - b.region.x0) / view.width) * 100}%`, height: `${((b.region.bottom - b.region.top) / view.height) * 100}%`,
            borderColor: b.color, background: `${b.color}22`,
          }}
        >
          {labels && b.label && <span style={{ background: b.color }}>{b.label}</span>}
        </div>
      ))}
    </div>
  );
}

function AnswerText({ text, onMarker, active }: { text: string; onMarker: (m: number) => void; active: number | null }) {
  const parts = text.split(/(\[\d+\])/g);
  return (
    <p className="answer">
      {parts.map((part, i) => {
        const m = /^\[(\d+)\]$/.exec(part);
        if (!m) return <span key={i}>{part}</span>;
        const marker = Number(m[1]);
        return <button key={i} className={`cite ${active === marker ? 'on' : ''}`} onClick={() => onMarker(marker)}>{marker}</button>;
      })}
    </p>
  );
}

function AskTab({ docs }: { docs: Doc[] }) {
  const [question, setQuestion] = useState(EXAMPLES[0]!);
  const [filters, setFilters] = useState<Filters>({});
  const [mode, setMode] = useState<Mode>('hybrid');
  const [rerank, setRerank] = useState(true);
  const [result, setResult] = useState<AskResponse | null>(null);
  const [active, setActive] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const ask = useCallback(async (q: string) => {
    setBusy(true); setError('');
    try {
      const r = await api.ask(q, filters, mode, rerank);
      setResult(r);
      setActive(r.cited_markers[0] ?? r.passages[0]?.marker ?? null);
    } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  }, [filters, mode, rerank]);

  const selected: Passage | undefined = result?.passages.find((p) => p.marker === active);

  return (
    <div className="layout2">
      <div>
        <section>
          <h2>Question</h2>
          <form onSubmit={(e) => { e.preventDefault(); void ask(question); }}>
            <textarea aria-label="question" value={question} onChange={(e) => setQuestion(e.target.value)} />
            <div className="actions">
              <FilterBar docs={docs} filters={filters} onChange={setFilters} />
              <select aria-label="mode" value={mode} onChange={(e) => setMode(e.target.value as Mode)}>
                <option value="hybrid">hybrid (RRF)</option><option value="lexical">full-text only</option><option value="vector">vector only</option>
              </select>
              <label className="muted"><input type="checkbox" checked={rerank} onChange={(e) => setRerank(e.target.checked)} /> rerank</label>
              <span className="spacer" />
              <button className="act" disabled={busy || question.trim().length < 3}>{busy ? 'Asking…' : 'Ask'}</button>
            </div>
          </form>
          <div className="presets">
            {EXAMPLES.map((q) => <button key={q} className="chip" onClick={() => { setQuestion(q); void ask(q); }}>{q}</button>)}
          </div>
          {error && <div className="err">{error}</div>}
        </section>
        {result && (
          <section>
            <h2>Answer</h2>
            <div className="badges">
              {result.abstained ? <span className="pill warnp">abstained</span> : <span className={`pill ${result.grounded ? 'okp' : 'badp'}`}>{result.grounded ? 'grounded' : 'NOT grounded'}</span>}
              <span className="pill">writer: {result.writer}</span>
              <span className="pill">{result.language}</span>
              <span className="pill mono">retrieve {result.timings_ms.retrieve} ms · rerank {result.timings_ms.rerank} ms · write {result.timings_ms.write} ms</span>
            </div>
            <AnswerText text={result.answer} onMarker={setActive} active={active} />
            {result.problems.length > 0 && <ul className="problems">{result.problems.map((p) => <li key={p}>{p}</li>)}</ul>}
            <h2 style={{ marginTop: 14 }}>Passages given to the writer</h2>
            <ol className="passages">
              {result.passages.map((p) => (
                <li key={p.marker} className={`${p.cited ? 'cited' : ''} ${active === p.marker ? 'sel' : ''}`} onClick={() => setActive(p.marker)}>
                  <div className="ph">
                    <b>[{p.marker}]</b> {p.company} · {p.fiscal_year} · {p.section} · <span className="mono">{p.pages_label}</span>
                    {p.kind === 'table' && <span className="pill">table</span>}
                    {p.cited && <span className="pill okp">cited</span>}
                  </div>
                  <div className="mono muted">
                    full-text #{p.lexical_rank ?? '–'} · vector #{p.vector_rank ?? '–'} · rrf {p.rrf_score.toFixed(4)}{p.rerank_score !== null && ` · rerank ${p.rerank_score.toFixed(3)}`}
                  </div>
                </li>
              ))}
            </ol>
          </section>
        )}
      </div>
      <div className="sticky">
        {selected ? (
          <section>
            <h2>Source [{selected.marker}] · {selected.company} · {selected.title} · {selected.pages_label}</h2>
            <pre className="snippet">{selected.content}</pre>
            {Array.from({ length: selected.page_end - selected.page_start + 1 }, (_, i) => selected.page_start + i).map((page) => (
              <PageCanvas key={page} documentId={selected.document_id} page={page} boxes={selected.regions.map((r) => ({ region: r, color: '#f2cc60' }))} />
            ))}
          </section>
        ) : (
          <section className="empty">Ask a question: the cited page appears here with the passage highlighted.</section>
        )}
      </div>
    </div>
  );
}

function HitList({ title, hits, rankKey }: { title: string; hits: Hit[]; rankKey: 'lexical_rank' | 'vector_rank' | null }) {
  return (
    <section>
      <h2>{title}</h2>
      {hits.length === 0 && <div className="empty">no matches</div>}
      <ol className="hits">
        {hits.map((h, i) => (
          <li key={h.chunk_id} style={{ borderLeftColor: `hsl(${hue(h.chunk_id)} 70% 60%)` }}>
            <div className="ph"><b>#{i + 1}</b> {h.company} · {h.fiscal_year} · <span className="mono">{h.pages_label}</span> {h.kind === 'table' && <span className="pill">table</span>}</div>
            <div className="muted">{h.section}</div>
            <div className="clip">{h.content.slice(0, 170)}{h.content.length > 170 ? '…' : ''}</div>
            <div className="mono muted">
              chunk {h.chunk_id}
              {rankKey === 'lexical_rank' && ` · ts_rank_cd ${h.lexical_score?.toFixed(3)}`}
              {rankKey === 'vector_rank' && ` · cosine dist ${h.vector_distance?.toFixed(3)}`}
              {rankKey === null && ` · ft #${h.lexical_rank ?? '–'} + vec #${h.vector_rank ?? '–'} → rrf ${h.rrf_score.toFixed(4)}`}
            </div>
          </li>
        ))}
      </ol>
    </section>
  );
}

function SearchTab({ docs }: { docs: Doc[] }) {
  const [query, setQuery] = useState('fraud losses relative to payment volume');
  const [filters, setFilters] = useState<Filters>({});
  const [result, setResult] = useState<SearchResponse | null>(null);
  const [error, setError] = useState('');
  const run = useCallback(() => { setError(''); api.search(query, filters).then(setResult).catch((e: Error) => setError(e.message)); }, [query, filters]);
  // compare once on open with the default query; later runs are explicit (the Compare button)
  useEffect(() => { run(); }, []);
  return (
    <>
      <section>
        <form className="actions" onSubmit={(e) => { e.preventDefault(); run(); }} style={{ marginTop: 0 }}>
          <input aria-label="query" style={{ flex: 1 }} value={query} onChange={(e) => setQuery(e.target.value)} />
          <FilterBar docs={docs} filters={filters} onChange={setFilters} />
          <button className="act">Compare</button>
        </form>
        <div className="muted" style={{ marginTop: 8 }}>
          Same query, three retrievers. Colors mark the same chunk across columns: hybrid rewards chunks both arms agree on (score = Σ 1/(60 + rank)).
        </div>
        {error && <div className="err">{error}</div>}
      </section>
      {result && (
        <div className="cols3">
          <HitList title="Full-text (tsvector, ts_rank_cd)" hits={result.lexical} rankKey="lexical_rank" />
          <HitList title="Vector (pgvector HNSW, cosine)" hits={result.vector} rankKey="vector_rank" />
          <HitList title="Hybrid (Reciprocal Rank Fusion)" hits={result.hybrid} rankKey={null} />
        </div>
      )}
    </>
  );
}

function DocumentsTab({ docs }: { docs: Doc[] }) {
  const [selected, setSelected] = useState<number | null>(null);
  const [detail, setDetail] = useState<DocDetail | null>(null);
  const [page, setPage] = useState(1);
  const [view, setView] = useState<PageView | null>(null);
  useEffect(() => { if (selected === null && docs[0]) setSelected(docs[0].id); }, [docs, selected]);
  useEffect(() => { if (selected !== null) { setPage(1); api.document(selected).then(setDetail).catch(() => undefined); } }, [selected]);
  useEffect(() => { if (selected !== null) api.page(selected, page).then(setView).catch(() => undefined); }, [selected, page]);
  return (
    <div className="layout2 docs">
      <div>
        <section>
          <h2>Filings</h2>
          <table>
            <thead><tr><th>Company</th><th>Filing</th><th className="num">Pages</th><th className="num">Chunks</th><th className="num">Tables</th></tr></thead>
            <tbody>
              {docs.map((d) => (
                <tr key={d.id} className={`row-click ${selected === d.id ? 'selrow' : ''}`} onClick={() => setSelected(d.id)}>
                  <td>{d.company}</td><td>{d.title} <span className="muted">({d.language}, {d.doc_type.replace('_', ' ')})</span></td>
                  <td className="num">{d.page_count}</td><td className="num">{d.chunk_count}</td><td className="num">{d.table_count}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
        {view && (
          <section>
            <h2>Chunks on page {page}</h2>
            {view.chunks.map((c) => (
              <div key={c.id} className="chunk" style={{ borderLeftColor: c.kind === 'table' ? '#a371f7' : `hsl(${hue(c.ordinal + 3)} 70% 60%)` }}>
                <div className="ph"><b>#{c.ordinal}</b> {c.section} {c.kind === 'table' && <span className="pill">table</span>} <span className="mono muted">pp. {c.page_start}-{c.page_end}</span></div>
                <pre className="snippet">{c.content}</pre>
              </div>
            ))}
          </section>
        )}
      </div>
      <div className="sticky">
        {detail && (
          <section>
            <h2>{detail.company} · {detail.title}</h2>
            <div className="actions" style={{ marginTop: 0, marginBottom: 10 }}>
              {Array.from({ length: detail.page_count }, (_, i) => i + 1).map((p) => (
                <button key={p} className={`chip ${p === page ? 'on' : ''}`} onClick={() => setPage(p)}>page {p}</button>
              ))}
              <span className="spacer" />
              <span className="mono muted">sha256 {detail.sha256.slice(0, 12)}… · {detail.embedding_model}</span>
            </div>
            {view && (
              <PageCanvas
                documentId={detail.id} page={page} labels
                boxes={view.chunks.flatMap((c) => c.regions.map((r) => ({ region: r, color: c.kind === 'table' ? '#a371f7' : `hsl(${hue(c.ordinal + 3)} 70% 60%)`, label: `#${c.ordinal}` })))}
              />
            )}
          </section>
        )}
      </div>
    </div>
  );
}

const CONFIGS = ['lexical', 'vector', 'hybrid', 'hybrid+rerank'];

function EvalTab() {
  const [run, setRun] = useState<EvalRun | null>(null);
  useEffect(() => { api.evalLatest().then(setRun).catch(() => undefined); }, []);
  if (!run) return <section className="empty">Loading…</section>;
  if (!run.available || !run.summary) return <section className="empty">No evaluation run yet: <span className="mono">python -m filings_rag eval</span></section>;
  const s = run.summary;
  const a = s.answers;
  return (
    <>
      <div className="stats">
        <div className="stat"><div className="v">{pct(s.retrieval['hybrid+rerank']?.['recall@5'] ?? 0)}</div><div className="l">recall@5 · hybrid + rerank</div></div>
        <div className="stat"><div className="v">{(s.retrieval['hybrid+rerank']?.mrr ?? 0).toFixed(3)}</div><div className="l">MRR · hybrid + rerank</div></div>
        <div className="stat"><div className="v">{pct(a.accuracy)}</div><div className="l">answer accuracy ({a.writer})</div></div>
        <div className="stat"><div className="v okc">{pct(a.grounded_rate)}</div><div className="l">answers passing the citation check</div></div>
        <div className="stat"><div className="v">{pct(a.abstention_on_unanswerable)}</div><div className="l">abstained when the corpus has no answer</div></div>
      </div>
      <div className="cols">
        <section>
          <h2>Retrieval · {s.answerable} answerable questions · relevance = right filing + every expected fact in the chunk</h2>
          <table>
            <thead><tr><th>Retriever</th><th className="num">R@1</th><th className="num">R@3</th><th className="num">R@5</th><th className="num">R@10</th><th>MRR</th><th className="num">p50</th><th className="num">p95</th></tr></thead>
            <tbody>
              {CONFIGS.map((c) => {
                const r = s.retrieval[c];
                if (!r) return null;
                return (
                  <tr key={c}>
                    <td><b>{c}</b></td>
                    {['recall@1', 'recall@3', 'recall@5', 'recall@10'].map((k) => <td key={k} className="num">{pct(r[k] ?? 0)}</td>)}
                    <td><div className="bars"><div className="row" style={{ gridTemplateColumns: '1fr 48px' }}><div className="t"><i style={{ width: `${(r.mrr ?? 0) * 100}%` }} /></div><span className="num">{(r.mrr ?? 0).toFixed(3)}</span></div></div></td>
                    <td className="num mono">{r.p50_ms} ms</td><td className="num mono">{r.p95_ms} ms</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </section>
        <section>
          <h2>recall@5 by question type</h2>
          <table>
            <thead><tr><th>Type</th>{CONFIGS.map((c) => <th key={c} className="num">{c}</th>)}</tr></thead>
            <tbody>
              {Object.entries(s['recall@5_by_kind']).map(([kind, row]) => (
                <tr key={kind}><td>{kind.replace('_', ' ')}</td>{CONFIGS.map((c) => <td key={c} className="num">{pct(row[c] ?? 0)}</td>)}</tr>
              ))}
            </tbody>
          </table>
          <p className="muted">Citation precision {pct(a.citation_precision)} · false abstentions {pct(a.false_abstention)} · config <span className="mono">{JSON.stringify(run.config)}</span></p>
        </section>
      </div>
      <section>
        <h2>Questions</h2>
        <table className="evaltable">
          <thead><tr><th>id</th><th>type</th><th>question</th>{CONFIGS.map((c) => <th key={c} className="num">rank · {c}</th>)}<th>answer</th></tr></thead>
          <tbody>
            {(run.items ?? []).map((it) => (
              <tr key={it.id}>
                <td className="mono">{it.id}</td><td>{it.kind.replace('_', ' ')}</td><td>{it.question}</td>
                {CONFIGS.map((c) => { const r = it[`rank_${c}`]; return <td key={c} className={`num ${r === 1 ? 'okc' : r == null ? 'muted' : ''}`}>{it.kind === 'unanswerable' ? '–' : r ?? '>10'}</td>; })}
                <td><span className={it.correct ? 'okc' : 'flag'}>{it.correct ? '✓' : '✗'}</span> <span className="muted">{it.answer.slice(0, 90)}{it.answer.length > 90 ? '…' : ''}</span></td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </>
  );
}
