from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, Form, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from filings_rag.application.ask import AskOptions
from filings_rag.application.errors import AppError, InvalidDocument
from filings_rag.composition import Container
from filings_rag.domain.documents import FilingMeta
from filings_rag.domain.grounding import Passage
from filings_rag.domain.retrieval import Hit, SearchFilters


class Filters(BaseModel):
    company: str | None = None
    fiscal_year: int | None = Field(default=None, ge=1990, le=2100)
    language: Literal["english", "turkish"] | None = None
    document_id: int | None = None

    def domain(self) -> SearchFilters:
        return SearchFilters(self.company or None, self.fiscal_year, self.language, self.document_id)


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    filters: Filters = Field(default_factory=Filters)
    mode: Literal["lexical", "vector", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=10)
    rerank: bool = True


class SearchIn(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    filters: Filters = Field(default_factory=Filters)
    limit: int = Field(default=10, ge=1, le=50)


def hit_out(hit: Hit) -> dict[str, Any]:
    return {
        "chunk_id": hit.chunk_id,
        "document_id": hit.document_id,
        "company": hit.company,
        "title": hit.title,
        "fiscal_year": hit.fiscal_year,
        "section": hit.section,
        "kind": hit.kind,
        "content": hit.content,
        "page_start": hit.page_start,
        "page_end": hit.page_end,
        "pages_label": hit.pages_label,
        "lexical_rank": hit.lexical_rank,
        "vector_rank": hit.vector_rank,
        "lexical_score": hit.lexical_score,
        "vector_distance": hit.vector_distance,
        "rrf_score": round(hit.rrf_score, 6),
        "rerank_score": hit.rerank_score,
        "regions": list(hit.regions),
    }


def passage_out(passage: Passage, cited: set[int]) -> dict[str, Any]:
    return {"marker": passage.marker, "cited": passage.marker in cited, **hit_out(passage.hit)}


def create_app(container: Container) -> FastAPI:
    app = FastAPI(
        title="filings-rag",
        version="1.0.0",
        description="Citation-grounded question answering over annual reports and disclosures. "
        "Hybrid retrieval (PostgreSQL full-text + pgvector HNSW, fused with RRF in one SQL query), reranking, "
        "and answers whose every sentence cites a page.",
    )
    app.add_middleware(
        CORSMiddleware, allow_origins=container.settings.cors_list, allow_methods=["*"], allow_headers=["*"]
    )

    @app.exception_handler(AppError)
    def app_error(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status, content={"error": type(exc).__name__, "detail": str(exc)})

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/stats")
    def stats() -> dict[str, Any]:
        return {
            **container.repo.stats(),
            "embedder": container.embedder.name,
            "writer": container.writer.name,
            "ef_search": container.settings.hnsw_ef_search,
        }

    @app.post("/ask")
    def ask(body: AskIn) -> dict[str, Any]:
        options = AskOptions(body.filters.domain(), body.mode, body.top_k, rerank=body.rerank)
        result = container.ask.ask(body.question, options)
        cited = set(result.cited_markers)
        return {
            "answer_id": result.answer_id,
            "question": result.question,
            "language": result.language,
            "answer": result.answer,
            "writer": result.writer,
            "grounded": result.grounded,
            "abstained": result.abstained,
            "problems": result.problems,
            "cited_markers": result.cited_markers,
            "passages": [passage_out(p, cited) for p in result.passages],
            "timings_ms": result.timings_ms,
        }

    @app.post("/search")
    def search(body: SearchIn) -> dict[str, Any]:
        compared = container.search.compare(body.query, body.filters.domain(), body.limit)
        return {mode: [hit_out(h) for h in hits] for mode, hits in compared.items()}

    @app.get("/answers")
    def answers(limit: Annotated[int, Query(ge=1, le=100)] = 20) -> list[dict[str, Any]]:
        return container.repo.recent_answers(limit)

    @app.get("/documents")
    def documents() -> list[dict[str, Any]]:
        return [vars(d) for d in container.repo.list_documents()]

    @app.post("/documents", status_code=201)
    async def upload(
        file: Annotated[UploadFile, File()],
        company: Annotated[str, Form(min_length=1, max_length=200)],
        title: Annotated[str, Form(min_length=1, max_length=200)],
        fiscal_year: Annotated[int, Form(ge=1990, le=2100)],
        language: Annotated[Literal["english", "turkish"], Form()],
        doc_type: Annotated[Literal["annual_report", "material_event", "other"], Form()] = "annual_report",
    ) -> dict[str, Any]:
        limit = container.settings.max_upload_mb * 1024 * 1024
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise InvalidDocument(f"file larger than {container.settings.max_upload_mb} MB")
        result = container.ingest.execute(data, FilingMeta(company, title, fiscal_year, doc_type, language))
        return vars(result)

    @app.get("/documents/{document_id}")
    def document(document_id: int) -> dict[str, Any]:
        doc = container.repo.get_document(document_id)
        return {**vars(doc), "tables": container.repo.document_tables(document_id)}

    @app.get("/documents/{document_id}/pages/{page_no}")
    def page(document_id: int, page_no: int) -> dict[str, Any]:
        return container.repo.page_view(document_id, page_no)

    @app.get("/documents/{document_id}/pages/{page_no}/image.png", response_class=Response)
    def page_image(document_id: int, page_no: int) -> Response:
        doc = container.repo.get_document(document_id)
        png = container.renderer.render_png(doc.sha256, container.repo.document_pdf(document_id), page_no)
        return Response(png, media_type="image/png", headers={"Cache-Control": "public, max-age=86400, immutable"})

    @app.get("/documents/{document_id}/file.pdf", response_class=Response)
    def document_file(document_id: int) -> Response:
        return Response(container.repo.document_pdf(document_id), media_type="application/pdf")

    @app.get("/eval/latest")
    def eval_latest() -> dict[str, Any]:
        run = container.repo.latest_eval_run()
        if run is None:
            return {"available": False}
        return {"available": True, **run}

    return app
