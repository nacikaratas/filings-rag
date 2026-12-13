# filings-rag

[![CI](https://github.com/nacikaratas/filings-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/nacikaratas/filings-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-3776ab)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-336791)
![mypy](https://img.shields.io/badge/mypy-strict-2a6db2)
![tests](https://img.shields.io/badge/tests-105%20passing-3fb950)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

**Ask questions about annual reports and stock-exchange disclosures (Turkish and English) and get answers in which every sentence cites a page, with the evidence highlighted on the rendered PDF.** Retrieval is hybrid (PostgreSQL full-text + pgvector HNSW, fused with Reciprocal Rank Fusion in one SQL statement), and every answer goes through a citation check that rejects invented numbers.

It is measured, not just demoed: a 44-question evaluation set reports recall@k and MRR per retriever, answer accuracy, citation precision and abstention on unanswerable questions, and CI fails if those numbers regress.

![demo](docs/screenshots/demo.gif)

> Day 14 of a 15-project portfolio ("Ledgerline", a fictional mid-size company's finance and ERP stack). The corpus is five **fictional** filings generated for this demo (`api/tools/make_corpus.py`); no real company's documents are used.

## Screenshots

| | |
|---|---|
| ![Turkish question with a cited answer and the passage highlighted on the PDF page](docs/screenshots/01-ask-turkish-cited-answer.png) | ![Answer read from a table row](docs/screenshots/02-ask-table-answer.png) |
| **Ask (Turkish):** cited answer, the passages the writer saw, ranks from each retriever, the evidence highlighted on the rendered page | **Tables:** cells are kept with their row and column labels, so "free cash flow" is answered from the table on page 2 |
| ![Abstention](docs/screenshots/03-ask-abstains.png) | ![Search lab](docs/screenshots/04-search-lab-three-retrievers.png) |
| **Abstention:** the CEO's salary is not in any filing, so the system says so instead of guessing | **Search lab:** the same query through full-text, vector and hybrid; colors mark the same chunk across columns |
| ![Documents](docs/screenshots/05-documents-chunk-layout.png) | ![Evaluation](docs/screenshots/06-evaluation.png) |
| **Documents:** layout-aware chunks drawn on the page (headings, paragraphs, tables as their own chunks) | **Evaluation:** recall@k / MRR per retriever, answer metrics, per-question ranks |

More: [per-question evaluation table](docs/screenshots/07-evaluation-questions.png) · [OpenAPI](docs/screenshots/08-openapi.png)

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        PDF[PDF bytes] --> P[pdfplumber parser<br/>lines + boxes + font sizes<br/>ruled tables]
        P --> C[Layout-aware chunker<br/>sections, paragraphs, tables<br/>contextual header, page regions]
        C --> E[Embedder<br/>hashing-v1 or OpenAI-compatible]
    end
    E --> DB[(PostgreSQL 16<br/>chunks: GENERATED tsvector + GIN<br/>vector 768 + HNSW<br/>pages, tables, answers, eval_runs)]
    subgraph Ask
        Q[Question] --> S["One SQL statement<br/>full-text arm ⟗ vector arm<br/>RRF: Σ 1/(60 + rank)"]
        S --> R[Reranker<br/>coverage, proximity,<br/>numbers, RRF prior]
        R --> W[Answer writer<br/>extractive or LLM]
        W --> G{Citation check<br/>markers valid?<br/>every sentence cited?<br/>numbers in cited passages?}
        G -- yes --> A[Answer + page citations]
        G -- "no (LLM)" --> F[Extractive fallback<br/>+ reported problems] --> A
    end
    DB <--> S
    A --> DB
    UI[Next.js console] <--> API[FastAPI] <--> Ask
```

Hexagonal layout: `domain/` (chunking, fusion, reranking, grounding, metrics: no I/O, 97-100% covered) → `application/` (ingest, ask, evaluate use cases against ports) → `infrastructure/` (PostgreSQL, pdfplumber, PDFium, embedders, LLM) → `interface/` (FastAPI). `composition.py` is the only place that picks adapters.

## Features

- **Ingestion**: PDF → lines with bounding boxes and font sizes → headings by font size, running headers/footers removed, paragraphs across page breaks, ruled tables as Markdown chunks + JSONB cells. Idempotent by SHA-256 (8 concurrent uploads of the same file → one document).
- **Hybrid retrieval in one SQL statement**: OR-tsquery in both Turkish and English configurations over a generated, weighted tsvector (GIN) + cosine kNN over HNSW, fused with RRF; filters (company, year, language, document) applied identically to both arms. Python and SQL fusion are asserted equal in tests.
- **Reranking**: coverage of the question's terms (Turkish-aware stems), proximity, numeric signal for "how much" questions, RRF prior. Swappable for a cross-encoder or LLM judge behind the `Reranker` port.
- **Cited answers**: `[n]` markers after every sentence, page labels, highlight regions on the rendered page (PDFium). Writers: extractive (keyless, cannot invent) or any OpenAI-compatible chat model (Gemini, Groq, Ollama, OpenAI).
- **Citation check on every answer**: invalid markers, uncited sentences and numbers missing from the cited passages are rejected; an LLM answer that fails falls back to the extractive answer and the problems are reported and stored.
- **Abstention**: "I could not find the answer…" when the passages do not support one, in the question's language.
- **Evaluation**: 44 questions (fact, table, paraphrase, cross-lingual, filter, unanswerable). Relevance is decided by content (right filing + every expected fact in the chunk), so the gold set survives re-chunking.
- **Audit trail**: every answer, the passages shown to the writer and which were cited, append-only.

## Results

`python -m filings_rag eval` on the bundled corpus (5 filings, 15 pages, 48 chunks), keyless configuration (`hashing-v1` embedder, extractive writer). Full output: [`eval/results.json`](eval/results.json).

| Retriever | recall@1 | recall@3 | recall@5 | MRR | p50 |
|---|---|---|---|---|---|
| full-text (ts_rank_cd) | 62.5% | 85.0% | 90.0% | 0.752 | 7.6 ms |
| vector (HNSW) | 55.0% | 82.5% | 95.0% | 0.702 | 5.6 ms |
| hybrid (RRF) | 67.5% | 85.0% | 95.0% | 0.789 | 9.6 ms |
| **hybrid + rerank** | **80.0%** | **95.0%** | **100%** | **0.878** | 11.7 ms |

| Answers (extractive writer) | |
|---|---|
| accuracy on 40 answerable questions (answer contains every expected fact) | 77.5% |
| answers passing the citation check | **100%** |
| abstained on the 4 unanswerable questions | **100%** |
| citation precision (cited passages that contain the fact) | 72.5% |
| false abstentions | 15% |

How to read this honestly:

- **The corpus is small and synthetic**, so recall@10 is 100% for every retriever and the absolute numbers say little about a 10,000-page corpus. What carries over is the *ordering*: hybrid beats both arms, and reranking moves the right chunk from rank 2-3 to rank 1.
- **`hashing-v1` is a lexical embedding** (feature hashing of stems and character n-grams). It helps with Turkish suffixes and typos, not with synonyms or translations; the cross-lingual questions are found mostly through names and numbers. With `EMBEDDER=openai` (e.g. Gemini `text-embedding-004`) the vector arm becomes semantic. Not run here: no API key was available, so no numbers are claimed for it.
- **The extractive writer's misses are paraphrases** ("lose to fraud" vs "fraud loss rate", "tackle its shortage of drivers" vs "driver academy") and cross-lingual questions, which is what an LLM writer is for; its answers are still never ungrounded.
- **Database performance at scale** is measured separately on 19,248 chunks: hybrid query **14.7 ms** (from 100.7 ms, see below), HNSW recall@10 = 1.0 at 2.2 ms vs 57.7 ms for an exact scan on 20k vectors. Details in [docs/database.md](docs/database.md).

## Tech stack

| Layer | Choice |
|---|---|
| API | Python 3.11, FastAPI, pydantic-settings, psycopg 3 (+ pool) |
| Database | PostgreSQL 16, pgvector (HNSW, iterative scans), generated `tsvector` + GIN, Turkish and English snowball stemming, plain-SQL migrations |
| PDF | pdfplumber (text lines, boxes, ruled tables), pypdfium2 (page rendering) |
| AI | provider-agnostic ports: `HashingEmbedder` / OpenAI-compatible embeddings; `ExtractiveWriter` / OpenAI-compatible chat (Gemini, Groq, Ollama) |
| UI | Next.js 15, React 19, TypeScript strict |
| Quality | ruff, mypy `--strict`, pytest, Testcontainers (`pgvector/pgvector:pg16`), Playwright screenshots, GitHub Actions |

## Quick start

```bash
docker compose up --build
```

- UI: http://localhost:3005 · API docs: http://localhost:8000/docs
- On first start the API applies the migrations, ingests the five demo filings and runs the evaluation once (a few seconds), so every tab has data.

With a real model (optional, `.env` next to `docker-compose.yml`, see `.env.example`):

```bash
ANSWER_WRITER=openai
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
LLM_API_KEY=...
LLM_MODEL=gemini-2.0-flash
# a semantic embedding model too (re-ingest: docker compose down -v):
EMBEDDER=openai
EMBEDDING_MODEL=text-embedding-004
```

Local development:

```bash
cd api && python -m venv .venv && .venv/Scripts/pip install -r requirements-dev.txt   # or .venv/bin/pip
docker run -d -p 5436:5432 -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=filings pgvector/pgvector:pg16
python -m filings_rag ingest            # data/filings/manifest.json
python -m filings_rag ask "What was Harborlight's fraud loss rate?"
python -m filings_rag eval --json ../eval/results.json
python -m filings_rag serve
cd ../web && npm ci && npm run dev      # http://localhost:3005
```

## API examples

```bash
# ask (filters and retriever are optional)
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Lodos Perakende'"'"'nin tahvil ihracındaki faiz oranı nedir?"}'
```

```json
{
  "answer": "İhraç 18 Haziran 2025 tarihinde nitelikli yatırımcılara satış yöntemiyle tamamlanmış; yıllık basit faiz oranı %46,5 olarak belirlenmiştir [1].",
  "writer": "extractive", "grounded": true, "abstained": false, "problems": [], "cited_markers": [1],
  "passages": [{ "marker": 1, "cited": true, "company": "Lodos Perakende A.Ş.", "section": "Özel Durum Açıklaması: Borçlanma Aracı İhracı (02.06.2025)",
                 "pages_label": "p. 1", "lexical_rank": 1, "vector_rank": 1, "rrf_score": 0.032787, "rerank_score": 0.826667,
                 "regions": [{ "page": 1, "x0": 62.69, "top": 273.01, "x1": 532.58, "bottom": 355.01 }] }, "…4 more"],
  "timings_ms": { "retrieve": 5.7, "rerank": 1.94, "write": 0.45 }
}
```

| Endpoint | |
|---|---|
| `POST /ask` | question → cited answer, passages with ranks and highlight regions, grounding verdict, timings |
| `POST /search` | the same query through `lexical`, `vector` and `hybrid` (Search lab) |
| `POST /documents` | multipart upload: `file`, `company`, `title`, `fiscal_year`, `language`, `doc_type` (idempotent by hash) |
| `GET /documents`, `/documents/{id}` | filings, with extracted tables |
| `GET /documents/{id}/pages/{n}` | page size, text and the chunks (with regions) on that page |
| `GET /documents/{id}/pages/{n}/image.png` · `/file.pdf` | rendered page · original PDF |
| `GET /answers` · `/eval/latest` · `/stats` | answer log · latest evaluation run · counts and index sizes |

## Tests

```bash
cd api
pytest -m "not integration"     # 67 unit tests, no Docker
pytest -m integration           # 38 Testcontainers tests on pgvector/pgvector:pg16
```

**105 tests**; domain and application layers 97-100% covered (93% overall). Highlights:

- the one-statement SQL fusion returns the same ids and scores as the Python `rrf` for four queries;
- filters apply to all three retrievers; the HNSW iterative scan returns a full page where a plain scan comes back short;
- 8 concurrent uploads of the same PDF create one document (this test found a real race, see below);
- an LLM that invents a number is rejected and replaced by the extractive answer, with the reason stored;
- the generated tsvector cannot be written, chunks cannot cite a page that does not exist, answers cannot be edited;
- the evaluation runs end to end and asserts the numbers this README claims (hybrid ≥ both arms, rerank > hybrid, recall@5 ≥ 95%, 100% grounded, 100% abstention).

## Project structure

```
api/
  filings_rag/
    domain/          text (Turkish-aware), documents, chunking, retrieval (RRF, reranker), grounding, evaluation
    application/     ports, ingest, ask (search + rerank + write + check), evaluate
    infrastructure/  pg (one-statement hybrid SQL), pdf_parser, render, embedders, llm, migrate
    interface/       api (FastAPI)
    composition.py   wiring;  __main__.py  CLI: serve | migrate | ingest | ask | eval
  tests/             unit + Testcontainers integration + HTTP
  tools/             make_corpus.py, bench_hnsw.py, explain_report.py
db/migrations/       0001_init.sql, 0002_planner_costs.sql
data/filings/        the five demo PDFs + manifest.json
eval/                questions.jsonl (44), results.json
web/                 Next.js console + Playwright screenshot script
docs/                adr/, database.md, explain-hybrid.txt, hnsw-benchmark.txt, screenshots/
```

## Engineering decisions

- [ADR 0001](docs/adr/0001-hybrid-search-in-one-sql-statement.md): hybrid search in PostgreSQL, fused with RRF in **one SQL statement** (and why the CTEs must be `NOT MATERIALIZED`).
- [ADR 0002](docs/adr/0002-layout-aware-chunking.md): layout-aware chunking with contextual headers and page regions.
- [ADR 0003](docs/adr/0003-grounding-check-and-keyless-defaults.md): every answer passes a citation check; keyless defaults that cannot hallucinate.

Bugs the tests and measurements caught (fixed, and kept as tests):

1. **Concurrent upload race.** Same bytes + same slug uploaded at once: the slug's unique index fired before `ON CONFLICT (sha256)` could decide, so the loser got a 409 instead of the existing document. Now the unique violation re-checks the hash after the winner commits.
2. **Hidden plan.** The hybrid query was 100.7 ms on 19k chunks because a CTE referenced twice was materialized: HNSW was replaced by a sequential scan of every embedding. `NOT MATERIALIZED` → 31.9 ms; SSD planner costs → 14.7 ms ([database.md](docs/database.md)).
3. **"Ltd. Şti." is not a sentence end.** The citation checker flagged half of a company name as an uncited sentence; sentence splitting is now abbreviation-aware.
4. **Cross-company answer.** For "Lodos Perakende's 2023 net profit" (not in the corpus) the extractive writer quoted Ledgerline's 2023 figure from a table. It now never quotes a company the question did not name; that question abstains correctly.
5. **Route shadowing.** `/pages/{n}.png` was matched by `/pages/{n}` and returned 422; the image route is now `/pages/{n}/image.png`.

## Deploying a live demo (free tiers, not set up here)

1. **Database: Neon** (free, pgvector available). Create a project, run `CREATE EXTENSION vector;`, copy the connection string.
2. **API: Render** (free web service, Docker). New → Web Service → this repo, Dockerfile path `api/Dockerfile`, Docker context `.`. Environment: `DATABASE_URL=<neon url>`, `CORS_ORIGINS=https://<your-vercel-app>.vercel.app`, optionally the `LLM_*` variables. On first boot it migrates, ingests the demo corpus and runs the evaluation.
3. **UI: Vercel.** Import the repo, root directory `web`, environment `NEXT_PUBLIC_API_URL=https://<your-render-service>.onrender.com`.
4. Free Render services sleep when idle: the first request after a pause takes ~30 s.

## Roadmap

- BM25 index with top-k inside the index (ParadeDB `pg_search`) to replace `ts_rank_cd` in the lexical arm (the remaining ~10 ms at 19k chunks).
- Cross-encoder reranker (e.g. `bge-reranker-v2-m3`) and a multilingual embedding model by default, with the evaluation run for each.
- NLI-based faithfulness judge on top of the numeric citation check.
- OCR for scanned filings, multi-column layout detection, KAP (Public Disclosure Platform) fetcher.
- Larger evaluation set with real public filings and human-labelled answers.

## License

MIT, see [LICENSE](LICENSE).

---

## 🇹🇷 Türkçe Özet

**filings-rag**, faaliyet raporları ve KAP tarzı özel durum açıklamaları (Türkçe ve İngilizce PDF) üzerinde soru cevaplayan, her cümlesine **sayfa numaralı kaynak** ekleyen ve kanıtı PDF sayfası üzerinde vurgulayan bir RAG sistemidir.

- **Hibrit arama tek SQL sorgusunda:** PostgreSQL full-text (Türkçe ve İngilizce kök bulma, GIN) + pgvector HNSW, Reciprocal Rank Fusion ile veritabanı içinde birleştiriliyor. Filtreler (şirket, yıl, dil) iki kola da aynı şekilde uygulanıyor. SQL ile Python füzyonunun birebir aynı sonucu verdiği testle kanıtlanıyor.
- **Yerleşim bilinçli bölümleme:** başlıklar font boyutundan, sayfa üst/alt bilgileri tekrar ve kenar boşluğundan bulunuyor; tablolar etiketleriyle ayrı parça; her parça sayfa aralığını ve vurgulama kutularını tutuyor.
- **Atıf denetimi:** her cevapta geçersiz işaret, kaynaksız cümle ve kaynakta olmayan sayı reddediliyor; LLM cevabı denetimi geçemezse çıkarımsal cevaba düşülüyor ve sorun kaydediliyor. Cevabı yoksa sistem uydurmak yerine "bulamadım" diyor.
- **Ölçüm:** 44 soruluk değerlendirme setinde hibrit + rerank: recall@5 %100, MRR 0,878 (tek başına full-text 0,752, vektör 0,702); cevapların %100'ü atıf denetimini geçiyor, cevapsız soruların %100'ünde çekimser kalınıyor. Korpus küçük ve sentetik, embedder anahtarsız (sözcüksel); README bunu açıkça yazıyor.
- **Veritabanı bulguları:** 19 bin parçada EXPLAIN ile iki gerçek sorun bulundu: iki kez kullanılan CTE'nin materialize edilmesi HNSW'yi devre dışı bırakıyordu, varsayılan `random_page_cost` GIN yerine tam tarama seçtiriyordu. Hibrit sorgu 100,7 ms'den 14,7 ms'ye indi. HNSW benchmark'ı: m=16, ef_search=80 ile recall@10 = 1,0, 2,2 ms (tam taramadan 26 kat hızlı).
- **Çalıştırma:** `docker compose up --build` → http://localhost:3005. Anahtar gerekmez; Gemini/Groq/Ollama için `.env.example`.
