"""Моделі ембедингів: Gemini для роботи, HashEmbedder для тестів без мережі."""
import hashlib
import math
import re
from typing import Protocol

from google import genai
from google.genai import types


class Embedder(Protocol):
    name: str                                   # потрапляє в метадані колекції

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


class GeminiEmbedder:
    """gemini-embedding-001: різні task_type для документів і запитів."""

    def __init__(self, model: str = "gemini-embedding-001", dim: int = 768,
                 batch_size: int = 50):
        self.model, self.dim, self.batch_size = model, dim, batch_size
        self.name = f"{model}:{dim}"
        self.calls = 0                          # лічильник запитів до API
        self._client = genai.Client()           # GEMINI_API_KEY з оточення

    def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            self.calls += 1
            response = self._client.models.embed_content(
                model=self.model,
                contents=texts[i:i + self.batch_size],
                config=types.EmbedContentConfig(
                    task_type=task, output_dimensionality=self.dim),
            )
            vectors += [_normalize(list(e.values)) for e in response.embeddings]
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class HashEmbedder:
    """Детерміновані «ембединги» з триграм символів. Лише для тестів:
    відображають лексичну, а не смислову схожість."""

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hash-trigram:{dim}"
        self.calls = 0

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            padded = f"#{word}#"
            for i in range(len(padded) - 2):
                digest = hashlib.md5(padded[i:i + 3].encode()).digest()
                vector[int.from_bytes(digest[:4], "little") % self.dim] += 1.0
        return _normalize(vector)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        return self._vector(text)


class Gemini2Embedder(GeminiEmbedder):
    """П.13: gemini-embedding-2 не підтримує task_type, тип задачі задається
    префіксом у тексті (формат із документації Gemini API):
    запит - "task: search result | query: ...", документ - "title: ... | text: ..."."""

    def __init__(self, dim: int = 768, batch_size: int = 50):
        super().__init__("gemini-embedding-2", dim, batch_size)

    def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        # Мультимодальна модель трактує список рядків як ОДИН вміст із кількома
        # частинами і повертає один вектор, тому кожен текст надсилаємо окремо.
        vectors: list[list[float]] = []
        for text in texts:
            self.calls += 1
            response = self._client.models.embed_content(
                model=self.model, contents=text,
                config=types.EmbedContentConfig(output_dimensionality=self.dim))
            vectors.append(_normalize(list(response.embeddings[0].values)))
        return vectors

    @staticmethod
    def _title(text: str) -> str:
        first = text.split("\n", 1)[0]
        return first.removeprefix("Нотатка: ").strip() if first.startswith("Нотатка: ") else "none"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([f"title: {self._title(t)} | text: {t}" for t in texts], "")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([f"task: search result | query: {text}"], "")[0]


class ChromaDefaultEmbedder:
    """П.13: стандартна модель Chroma all-MiniLM-L6-v2 (локально, ONNX, 384 виміри).
    Модель завантажується один раз у ~/.cache/chroma; ключ API не потрібен."""

    def __init__(self):
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
        self._fn = DefaultEmbeddingFunction()
        self.name = "all-MiniLM-L6-v2:384"
        self.calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [_normalize([float(x) for x in v]) for v in self._fn(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
