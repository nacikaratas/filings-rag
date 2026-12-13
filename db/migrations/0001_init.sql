-- filings-rag schema: filings -> pages -> chunks (+ full-text and vector indexes), answers with citations, eval runs.
CREATE EXTENSION IF NOT EXISTS vector;

-- Every filing is stored once (sha256), with its original bytes so pages can be rendered and cited.
CREATE TABLE documents (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    slug            text NOT NULL UNIQUE CHECK (slug ~ '^[a-z0-9][a-z0-9-]*$'),
    company         text NOT NULL CHECK (btrim(company) <> ''),
    title           text NOT NULL CHECK (btrim(title) <> ''),
    fiscal_year     smallint NOT NULL CHECK (fiscal_year BETWEEN 1990 AND 2100),
    doc_type        text NOT NULL CHECK (doc_type IN ('annual_report', 'material_event', 'other')),
    language        regconfig NOT NULL CHECK (language IN ('english'::regconfig, 'turkish'::regconfig)),
    sha256          char(64) NOT NULL UNIQUE CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    pdf             bytea NOT NULL CHECK (octet_length(pdf) > 0),
    page_count      integer NOT NULL CHECK (page_count > 0),
    embedding_model text NOT NULL,
    ingested_at     timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX documents_company_year_idx ON documents (lower(company), fiscal_year);

CREATE TABLE pages (
    document_id bigint NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    page_no     integer NOT NULL CHECK (page_no > 0),
    width       real NOT NULL CHECK (width > 0),
    height      real NOT NULL CHECK (height > 0),
    text        text NOT NULL,
    PRIMARY KEY (document_id, page_no)
);

-- One row per retrievable passage. The tsvector is generated from the contextual header + body with the filing's own
-- text-search configuration (Turkish or English stemming), so it can never drift from the content.
CREATE TABLE chunks (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id bigint NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    ordinal     integer NOT NULL CHECK (ordinal >= 0),
    kind        text NOT NULL CHECK (kind IN ('text', 'table')),
    section     text NOT NULL,
    header      text NOT NULL,
    content     text NOT NULL CHECK (btrim(content) <> ''),
    page_start  integer NOT NULL,
    page_end    integer NOT NULL,
    regions     jsonb NOT NULL CHECK (jsonb_typeof(regions) = 'array' AND jsonb_array_length(regions) > 0),
    token_count integer NOT NULL CHECK (token_count > 0),
    ts_config   regconfig NOT NULL CHECK (ts_config IN ('english'::regconfig, 'turkish'::regconfig)),
    tsv         tsvector GENERATED ALWAYS AS (
                    setweight(to_tsvector(ts_config, header), 'B') || setweight(to_tsvector(ts_config, content), 'A')
                ) STORED,
    embedding   vector(768) NOT NULL,
    UNIQUE (document_id, ordinal),
    CHECK (page_end >= page_start),
    -- a cited page must exist: both ends of the span reference real pages of the same filing
    FOREIGN KEY (document_id, page_start) REFERENCES pages (document_id, page_no) ON DELETE CASCADE,
    FOREIGN KEY (document_id, page_end) REFERENCES pages (document_id, page_no) ON DELETE CASCADE
);

-- Full-text arm: GIN over the generated tsvector.
CREATE INDEX chunks_tsv_idx ON chunks USING gin (tsv);
-- Vector arm: HNSW on cosine distance. m / ef_construction were chosen with the benchmark in docs/database.md;
-- ef_search is set per query (SET LOCAL) by the repository.
CREATE INDEX chunks_embedding_hnsw_idx ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
-- FK lookups and page view ("which chunks are on page N?").
CREATE INDEX chunks_document_pages_idx ON chunks (document_id, page_start, page_end);

-- Structured copy of every extracted table, for the document view and for callers that want cells, not Markdown.
CREATE TABLE extracted_tables (
    chunk_id bigint PRIMARY KEY REFERENCES chunks (id) ON DELETE CASCADE,
    rows     jsonb NOT NULL CHECK (jsonb_typeof(rows) = 'array' AND jsonb_array_length(rows) >= 2)
);

-- Answer log: what was asked, what was answered, by which writer, and whether it passed the grounding check.
CREATE TABLE answers (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    question   text NOT NULL CHECK (btrim(question) <> ''),
    language   text NOT NULL,
    answer     text NOT NULL,
    writer     text NOT NULL,
    grounded   boolean NOT NULL,
    abstained  boolean NOT NULL,
    problems   jsonb NOT NULL DEFAULT '[]' CHECK (jsonb_typeof(problems) = 'array'),
    options    jsonb NOT NULL,
    timings    jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    -- an abstention is grounded by definition (it claims nothing); `problems` may still list a rejected LLM draft
    CHECK (NOT abstained OR grounded)
);
CREATE INDEX answers_created_idx ON answers (created_at DESC);
-- "show me the answers that failed grounding": a small partial index instead of a full one on a boolean
CREATE INDEX answers_ungrounded_idx ON answers (created_at DESC) WHERE NOT grounded;

-- Which passages the writer saw (cited = referenced by a marker in the answer).
CREATE TABLE answer_passages (
    answer_id bigint NOT NULL REFERENCES answers (id) ON DELETE CASCADE,
    marker    smallint NOT NULL CHECK (marker > 0),
    chunk_id  bigint REFERENCES chunks (id) ON DELETE SET NULL,
    cited     boolean NOT NULL,
    PRIMARY KEY (answer_id, marker)
);
CREATE INDEX answer_passages_chunk_idx ON answer_passages (chunk_id);

-- Answers are an audit trail: no edits after the fact.
CREATE FUNCTION forbid_update() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION '% rows are append-only', TG_TABLE_NAME USING ERRCODE = 'restrict_violation';
END $$;
CREATE TRIGGER answers_append_only BEFORE UPDATE ON answers FOR EACH ROW EXECUTE FUNCTION forbid_update();
CREATE TRIGGER answer_passages_append_only BEFORE UPDATE ON answer_passages FOR EACH ROW EXECUTE FUNCTION forbid_update();

CREATE TABLE eval_runs (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    config     jsonb NOT NULL,
    summary    jsonb NOT NULL,
    items      jsonb NOT NULL CHECK (jsonb_typeof(items) = 'array'),
    created_at timestamptz NOT NULL DEFAULT now()
);

-- Build an OR-query from free text in the given configuration: "net profit 2025" -> 'net' | 'profit' | '2025'.
-- plainto_tsquery ANDs every term, which is right for a search box but wrong for ranking passages against a question.
CREATE FUNCTION or_tsquery(cfg regconfig, q text) RETURNS tsquery LANGUAGE sql IMMUTABLE PARALLEL SAFE AS $$
    SELECT coalesce(
        (SELECT string_agg(quote_literal(lexeme), ' | ')::tsquery
           FROM unnest(tsvector_to_array(to_tsvector(cfg, q))) AS lexeme),
        ''::tsquery)
$$;
