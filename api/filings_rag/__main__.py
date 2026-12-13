from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from filings_rag.config import Settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="filings_rag")
    sub = parser.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve", help="migrate, seed the demo corpus if empty, and serve the HTTP API")
    serve.add_argument("--port", type=int, default=8000)
    sub.add_parser("migrate", help="apply SQL migrations")
    ingest = sub.add_parser("ingest", help="ingest the filings listed in <dir>/manifest.json")
    ingest.add_argument("directory", nargs="?", default=None)
    evaluate = sub.add_parser("eval", help="run the evaluation set and print (and store) the report")
    evaluate.add_argument("--file", default=None)
    evaluate.add_argument("--no-save", action="store_true")
    evaluate.add_argument("--json", default=None, help="also write the summary to this file")
    ask = sub.add_parser("ask", help="ask one question from the command line")
    ask.add_argument("question")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = Settings()

    from filings_rag.infrastructure.migrate import migrate

    if args.cmd == "migrate":
        print("applied:", migrate(settings.database_url) or "nothing to do")
        return 0
    migrate(settings.database_url)

    from filings_rag.composition import build, ingest_corpus

    container = build(settings)
    if args.cmd == "ingest":
        directory = Path(args.directory) if args.directory else settings.corpus_dir
        for r in ingest_corpus(container, directory):
            print(
                f"{'new ' if r.created else 'kept'}  {r.slug:50s} pages={r.pages} chunks={r.chunks} tables={r.tables}"
            )
        return 0
    if args.cmd == "ask":
        result = container.ask.ask(args.question, persist=False)
        print(result.answer)
        for p in result.passages:
            mark = "*" if p.marker in result.cited_markers else " "
            print(f" {mark}[{p.marker}] {p.hit.company} {p.hit.fiscal_year} · {p.hit.section} · {p.hit.pages_label}")
        print("grounded:", result.grounded, result.problems or "")
        return 0
    if args.cmd == "eval":
        from filings_rag.application.evaluate import load_questions

        if not container.repo.list_documents():
            ingest_corpus(container, settings.corpus_dir)
        questions = load_questions(Path(args.file) if args.file else settings.eval_file)
        summary, items = container.evaluation.run(questions)
        config = {
            "embedder": container.embedder.name,
            "writer": container.writer.name,
            "ef_search": settings.hnsw_ef_search,
        }
        if not args.no_save:
            container.repo.save_eval_run(config, summary, items)
        text = json.dumps({"config": config, **summary}, ensure_ascii=False, indent=2)
        if args.json:
            Path(args.json).write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0

    if settings.seed_on_start and not container.repo.list_documents():
        ingest_corpus(container, settings.corpus_dir)
        if container.repo.latest_eval_run() is None and settings.eval_file.exists():
            # a fresh demo stack shows its evaluation right away (a few seconds on the bundled corpus)
            from filings_rag.application.evaluate import load_questions

            summary, items = container.evaluation.run(load_questions(settings.eval_file))
            config = {"embedder": container.embedder.name, "writer": container.writer.name}
            container.repo.save_eval_run(config, summary, items)
    import uvicorn

    from filings_rag.interface.api import create_app

    uvicorn.run(create_app(container), host="0.0.0.0", port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
