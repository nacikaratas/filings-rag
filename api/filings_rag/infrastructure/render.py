"""Page images for the citation viewer, rendered from the stored PDF bytes with PDFium (no system packages)."""

from __future__ import annotations

import io
from collections import OrderedDict
from threading import Lock

import pypdfium2 as pdfium

from filings_rag.application.errors import NotFound


class PageRenderer:
    def __init__(self, scale: float = 1.5, cache_size: int = 64) -> None:
        self.scale = scale
        self.cache_size = cache_size
        self._cache: OrderedDict[tuple[str, int], bytes] = OrderedDict()
        self._lock = Lock()  # PDFium is not thread-safe

    def render_png(self, cache_key: str, pdf: bytes, page_no: int) -> bytes:
        key = (cache_key, page_no)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            document = pdfium.PdfDocument(pdf)
            try:
                if not 1 <= page_no <= len(document):
                    raise NotFound(f"page {page_no} not found")
                image = document[page_no - 1].render(scale=self.scale).to_pil()
            finally:
                document.close()
            buffer = io.BytesIO()
            image.save(buffer, format="PNG", optimize=True)
            png = buffer.getvalue()
            self._cache[key] = png
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
            return png
