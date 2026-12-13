# Build context is the repository root (the image also carries the migrations, the demo corpus and the eval set).
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MIGRATIONS_DIR=/srv/migrations CORPUS_DIR=/srv/data/filings EVAL_FILE=/srv/eval/questions.jsonl
WORKDIR /srv
COPY api/requirements.txt .
RUN pip install -r requirements.txt
COPY api/filings_rag ./filings_rag
COPY db/migrations ./migrations
COPY data/filings ./data/filings
COPY eval ./eval
RUN useradd -m svc && chown -R svc /srv
USER svc
EXPOSE 8000
HEALTHCHECK --interval=5s --timeout=3s --retries=40 CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["python", "-m", "filings_rag", "serve", "--port", "8000"]
