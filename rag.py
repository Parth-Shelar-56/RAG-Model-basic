"""Minimal RAG core: load -> chunk -> embed (Gemini) -> retrieve -> generate (Gemini)."""
from __future__ import annotations

import io
import re
import time
from dataclasses import dataclass
from typing import Iterator

import numpy as np
from google import genai
from google.genai import types
from pypdf import PdfReader

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768          # gemini-embedding-001 supports 128-3072 (Matryoshka)
EMBED_BATCH = 100        # API max texts per embed request

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the provided "
    "context excerpts. Cite the excerpts you use inline like [1], [2]. If the "
    "context does not contain the answer, say you couldn't find it in the "
    "documents instead of guessing. Be concise and accurate."
)


# ----------------------------------------------------------------------------
# Loading & chunking
# ----------------------------------------------------------------------------
@dataclass
class Chunk:
    text: str
    source: str
    page: int | None = None


def extract_pages(name: str, data: bytes) -> list[tuple[str, int | None]]:
    """Return [(text, page_number_or_None)] for a PDF / TXT / MD file."""
    if name.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        return [(p.extract_text() or "", i + 1) for i, p in enumerate(reader.pages)]
    return [(data.decode("utf-8", errors="ignore"), None)]


def split_text(text: str, size: int = 1000, overlap: int = 200) -> list[str]:
    """Sliding-window splitter that prefers to cut at sentence/word boundaries."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks, start, n = [], 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            window = text[start:end]
            cut = max(window.rfind(". "), window.rfind("? "), window.rfind("! "))
            if cut < size * 0.5:               # no good sentence break -> use a space
                cut = window.rfind(" ")
            if cut > 0:
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def build_chunks(name: str, data: bytes, size: int, overlap: int) -> list[Chunk]:
    out: list[Chunk] = []
    for text, page in extract_pages(name, data):
        out += [Chunk(t, name, page) for t in split_text(text, size, overlap)]
    return out


# ----------------------------------------------------------------------------
# Vector store (in-memory, cosine similarity via normalized dot product)
# ----------------------------------------------------------------------------
class VectorStore:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.matrix = np.empty((0, EMBED_DIM), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def sources(self) -> list[str]:
        return sorted({c.source for c in self.chunks})

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        self.chunks += chunks
        self.matrix = np.vstack([self.matrix, embeddings.astype(np.float32)])

    def remove_source(self, source: str) -> None:
        keep = [i for i, c in enumerate(self.chunks) if c.source != source]
        self.chunks = [self.chunks[i] for i in keep]
        self.matrix = self.matrix[keep] if keep else np.empty((0, EMBED_DIM), dtype=np.float32)

    def search(self, query_vec: np.ndarray, k: int = 5) -> list[tuple[Chunk, float]]:
        if not len(self):
            return []
        scores = self.matrix @ query_vec.astype(np.float32)
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]


# ----------------------------------------------------------------------------
# Gemini wrapper
# ----------------------------------------------------------------------------
class GeminiRAG:
    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite") -> None:
        self.client = genai.Client(api_key=api_key)
        self.model = model

    # -- embeddings ---------------------------------------------------------
    def embed(self, texts: list[str], task_type: str) -> np.ndarray:
        vecs: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH):
            batch = texts[i : i + EMBED_BATCH]
            resp = self._retry(
                lambda b=batch: self.client.models.embed_content(
                    model=EMBED_MODEL,
                    contents=b,
                    config=types.EmbedContentConfig(
                        task_type=task_type, output_dimensionality=EMBED_DIM
                    ),
                )
            )
            vecs += [e.values for e in resp.embeddings]
        arr = np.array(vecs, dtype=np.float32)
        # Truncated Matryoshka embeddings are not unit-length -> normalize
        return arr / np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12, None)

    def embed_documents(self, chunks: list[Chunk]) -> np.ndarray:
        return self.embed([c.text for c in chunks], "RETRIEVAL_DOCUMENT")

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed([query], "RETRIEVAL_QUERY")[0]

    # -- generation ---------------------------------------------------------
    def stream_answer(
        self,
        question: str,
        hits: list[tuple[Chunk, float]],
        history: list[dict],
        temperature: float = 0.3,
    ) -> Iterator[str]:
        context = "\n\n".join(
            f"[{i}] (source: {c.source}"
            + (f", page {c.page}" if c.page else "")
            + f")\n{c.text}"
            for i, (c, _) in enumerate(hits, 1)
        ) or "(no documents have been indexed)"

        contents = [
            types.Content(
                role="user" if m["role"] == "user" else "model",
                parts=[types.Part(text=m["content"])],
            )
            for m in history[-6:]          # last 3 exchanges for follow-ups
        ]
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part(text=f"Context:\n{context}\n\nQuestion: {question}")],
            )
        )

        for chunk in self.client.models.generate_content_stream(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT, temperature=temperature
            ),
        ):
            if chunk.text:
                yield chunk.text

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _retry(fn, attempts: int = 4):
        for i in range(attempts):
            try:
                return fn()
            except Exception as e:  # rate limits / transient errors
                if i == attempts - 1 or not any(
                    s in str(e) for s in ("429", "500", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")
                ):
                    raise
                time.sleep(2**i)