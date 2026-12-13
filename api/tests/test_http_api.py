from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from filings_rag.composition import Container
from filings_rag.interface.api import create_app
from tests.helpers import CORPUS

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def client(container: Container) -> Iterator[TestClient]:
    with TestClient(create_app(container)) as c:
        yield c


def _doc_id(client: TestClient, slug: str) -> int:
    return int(next(d["id"] for d in client.get("/documents").json() if d["slug"] == slug))


def test_health_and_stats(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    stats = client.get("/stats").json()
    assert stats["documents"] >= 5 and stats["embedder"] == "hashing-v1" and stats["writer"] == "extractive"


def test_ask_returns_answer_citations_regions_and_timings(client: TestClient) -> None:
    response = client.post("/ask", json={"question": "Lodos Perakende'nin tahvil ihracındaki faiz oranı nedir?"})
    assert response.status_code == 200
    body = response.json()
    assert "%46,5" in body["answer"] and body["grounded"] and not body["abstained"]
    cited = [p for p in body["passages"] if p["cited"]]
    assert cited and cited[0]["company"] == "Lodos Perakende A.Ş." and cited[0]["pages_label"] == "p. 1"
    assert cited[0]["regions"] and {"x0", "top", "x1", "bottom", "page"} <= set(cited[0]["regions"][0])
    assert set(body["timings_ms"]) == {"retrieve", "rerank", "write"}
    assert body["answer_id"] in [a["id"] for a in client.get("/answers").json()]


def test_ask_with_filters_and_without_reranking(client: TestClient) -> None:
    body = client.post(
        "/ask",
        json={
            "question": "Ledgerline'ın FAVÖK marjı yüzde kaç oldu?",
            "filters": {"fiscal_year": 2024},
            "mode": "lexical",
            "rerank": False,
            "top_k": 3,
        },
    ).json()
    assert len(body["passages"]) <= 3 and all(p["fiscal_year"] == 2024 for p in body["passages"])
    assert all(p["rerank_score"] is None for p in body["passages"])


def test_search_compares_the_three_retrievers(client: TestClient) -> None:
    body = client.post("/search", json={"query": "open banking share of volume", "limit": 5}).json()
    assert set(body) == {"lexical", "vector", "hybrid"}
    assert all(len(hits) <= 5 for hits in body.values())
    assert all(h["lexical_rank"] is not None for h in body["lexical"])
    assert all(h["vector_rank"] is not None for h in body["vector"])


def test_validation_errors(client: TestClient) -> None:
    assert client.post("/ask", json={"question": "?"}).status_code == 422
    assert client.post("/ask", json={"question": "valid?", "mode": "bm25"}).status_code == 422
    assert client.post("/search", json={"query": "x", "limit": 500}).status_code == 422


def test_document_detail_page_json_and_png(client: TestClient) -> None:
    doc_id = _doc_id(client, "ledgerline-2025-faaliyet-raporu")
    detail = client.get(f"/documents/{doc_id}").json()
    assert detail["page_count"] == 4 and detail["language"] == "turkish" and len(detail["tables"]) == 2
    page = client.get(f"/documents/{doc_id}/pages/2").json()
    assert page["page_no"] == 2 and any(c["kind"] == "table" for c in page["chunks"])
    png = client.get(f"/documents/{doc_id}/pages/2/image.png")
    assert png.status_code == 200 and png.headers["content-type"] == "image/png" and png.content[:4] == b"\x89PNG"
    pdf = client.get(f"/documents/{doc_id}/file.pdf")
    assert pdf.content.startswith(b"%PDF")


def test_missing_documents_and_pages_are_404(client: TestClient) -> None:
    assert client.get("/documents/999999").status_code == 404
    doc_id = _doc_id(client, "corvane-logistics-2025-annual-report")
    assert client.get(f"/documents/{doc_id}/pages/99").status_code == 404
    assert client.get(f"/documents/{doc_id}/pages/99/image.png").status_code == 404


def test_upload_is_idempotent_and_rejects_non_pdfs(client: TestClient, cleanup_documents: list[int]) -> None:
    data = (CORPUS / "harborlight-payments-2025-annual-report.pdf").read_bytes() + b"\n%upload-test\n"
    form = {
        "company": "Harborlight Payments Ltd",
        "title": "Annual Report 2025 (re-upload)",
        "fiscal_year": "2025",
        "language": "english",
    }
    first = client.post("/documents", data=form, files={"file": ("h.pdf", data, "application/pdf")})
    assert first.status_code == 201, first.text
    cleanup_documents.append(first.json()["document_id"])
    assert first.json()["created"] and first.json()["chunks"] == 9
    second = client.post("/documents", data=form, files={"file": ("h.pdf", data, "application/pdf")})
    assert second.json()["created"] is False and second.json()["document_id"] == first.json()["document_id"]
    bad = client.post("/documents", data=form, files={"file": ("x.pdf", b"hello", "application/pdf")})
    assert bad.status_code == 422 and bad.json()["error"] == "InvalidDocument"
    assert (
        client.post("/documents", data={**form, "language": "german"}, files={"file": ("h.pdf", data)}).status_code
        == 422
    )


def test_eval_latest_reports_a_stored_run(client: TestClient, container: Container) -> None:
    container.repo.save_eval_run({"embedder": "hashing-v1"}, {"questions": 1}, [])
    body = client.get("/eval/latest").json()
    assert body["available"] and body["summary"] == {"questions": 1}


def test_cors_allows_the_configured_origin(client: TestClient) -> None:
    response = client.options("/ask", headers={"Origin": "http://test", "Access-Control-Request-Method": "POST"})
    assert response.headers["access-control-allow-origin"] == "http://test"
