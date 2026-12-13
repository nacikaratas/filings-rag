"""Embedding adapters.

HashingEmbedder is the keyless default: deterministic, dependency-free, fast. It is a *lexical* embedding (signed
feature hashing of word stems and character n-grams), so it rescues morphology and typos ("gelirlerindeki" vs
"gelir", "reveune") but NOT synonyms or translations. The README and the evaluation say so; a real embedding model is
one environment variable away (OpenAICompatibleEmbedder: Gemini, OpenAI, Ollama, any /v1/embeddings endpoint).
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict

import httpx

from filings_rag.domain.text import STOPWORDS, fold, stem, words

EMBEDDING_DIM = 768  # fixed by the vector(768) column; matches Gemini text-embedding-004 and nomic-embed-text


class HashingEmbedder:
    name = "hashing-v1"
    dim = EMBEDDING_DIM

    def __init__(self, ngram: int = 4, ngram_weight: float = 0.35) -> None:
        self.ngram = ngram
        self.ngram_weight = ngram_weight

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        features: defaultdict[str, float] = defaultdict(float)
        for token in words(text):
            if token in STOPWORDS:
                continue
            features[f"w:{stem(token)}"] += 1.0
            padded = f"<{fold(token)}>"
            for i in range(max(1, len(padded) - self.ngram + 1)):
                features[f"c:{padded[i : i + self.ngram]}"] += self.ngram_weight
        vector = [0.0] * self.dim
        for feature, weight in features.items():
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "little")
            sign = 1.0 if value & 1 else -1.0
            damped = 1.0 + math.log(weight) if weight > 1.0 else weight  # sublinear term frequency
            vector[(value >> 1) % self.dim] += sign * damped
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0:
            vector[0] = 1.0  # cosine distance is undefined for the zero vector; give empty text a fixed direction
            return vector
        return [v / norm for v in vector]


class OpenAICompatibleEmbedder:
    """POST {base_url}/embeddings. Works with OpenAI, Gemini's OpenAI-compatible endpoint and Ollama."""

    dim = EMBEDDING_DIM

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        send_dimensions: bool = False,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.name = f"openai:{model}"
        self.model = model
        self.send_dimensions = send_dimensions
        self.client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            transport=transport,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        body: dict[str, object] = {"model": self.model, "input": texts}
        if self.send_dimensions:
            body["dimensions"] = self.dim
        response = self.client.post("/embeddings", json=body)
        response.raise_for_status()
        data = sorted(response.json()["data"], key=lambda d: d["index"])
        vectors = [[float(x) for x in d["embedding"]] for d in data]
        if len(vectors) != len(texts) or any(len(v) != self.dim for v in vectors):
            raise ValueError(f"{self.model} returned vectors that do not match {len(texts)} x {self.dim}")
        return vectors
