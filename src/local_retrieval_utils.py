"""Local retrieval helpers used when external vector services are unavailable."""

from __future__ import annotations

import hashlib
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).parent.parent
STANDARDIZED_DIR = PROJECT_DIR / "data" / "standardized"

TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)
STOPWORDS = {
    "và",
    "là",
    "của",
    "có",
    "cho",
    "với",
    "theo",
    "được",
    "các",
    "một",
    "những",
    "trong",
    "về",
    "đến",
    "khi",
    "này",
    "đã",
    "từ",
    "để",
    "tại",
    "do",
    "bị",
}


def tokenize(text: str) -> list[str]:
    return [
        token
        for token in TOKEN_RE.findall(text.lower())
        if len(token) > 1 and token not in STOPWORDS
    ]


def load_markdown_documents() -> list[dict]:
    documents: list[dict] = []
    if not STANDARDIZED_DIR.exists():
        return documents

    for md_file in sorted(STANDARDIZED_DIR.rglob("*.md")):
        if md_file.name.startswith("."):
            continue

        content = md_file.read_text(encoding="utf-8").strip()
        if not content:
            continue

        relative_path = md_file.relative_to(PROJECT_DIR).as_posix()
        doc_type = "legal" if "legal" in md_file.parts else "news"
        title = _extract_title(content, md_file.stem)
        markdown_metadata = _extract_markdown_metadata(content)
        year = _extract_year(
            markdown_metadata.get("published", "")
            or markdown_metadata.get("crawled", "")
            or content
        )
        documents.append(
            {
                "content": content,
                "metadata": {
                    "source": md_file.name,
                    "path": relative_path,
                    "type": doc_type,
                    "title": title,
                    "source_url": markdown_metadata.get("source", ""),
                    "published": markdown_metadata.get("published", ""),
                    "crawled": markdown_metadata.get("crawled", ""),
                    "year": year,
                },
            }
        )

    return documents


def _extract_markdown_metadata(content: str) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for line in content.splitlines()[:20]:
        match = re.match(r"^\*\*(Source|Published|Crawled|Document type):\*\*\s*(.*)$", line)
        if match:
            metadata[match.group(1).lower().replace(" ", "_")] = match.group(2).strip()
    return metadata


def _extract_year(text: str) -> str:
    match = re.search(r"\b(20\d{2}|19\d{2})\b", text)
    return match.group(1) if match else "n.d."


def _extract_title(content: str, fallback: str) -> str:
    for line in content.splitlines():
        line = line.strip()
        if line.startswith("#"):
            return line.lstrip("#").strip() or fallback
    return fallback


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        raw_end = min(start + chunk_size, len(text))
        end = raw_end
        if raw_end < len(text):
            whitespace = text.rfind(" ", start, raw_end)
            if whitespace > start + int(chunk_size * 0.6):
                end = whitespace

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break
        start = max(0, end - chunk_overlap)

    return chunks


def chunk_markdown_documents(
    documents: list[dict], chunk_size: int, chunk_overlap: int
) -> list[dict]:
    chunks: list[dict] = []
    for doc in documents:
        for index, chunk_text in enumerate(
            split_text(doc["content"], chunk_size, chunk_overlap)
        ):
            chunks.append(
                {
                    "content": chunk_text,
                    "metadata": {**doc["metadata"], "chunk_index": index},
                }
            )
    return chunks


def hash_embedding(text: str, dim: int = 384) -> list[float]:
    vector = np.zeros(dim, dtype=np.float32)
    for token in tokenize(text):
        digest = hashlib.md5(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign

    norm = float(np.linalg.norm(vector))
    if norm:
        vector /= norm
    return vector.tolist()


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    a = np.asarray(left, dtype=np.float32)
    b = np.asarray(right, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


@lru_cache(maxsize=1)
def get_local_chunks() -> tuple[dict, ...]:
    # Import lazily to avoid circular import during task4 tests.
    from .task4_chunking_indexing import CHUNK_OVERLAP, CHUNK_SIZE

    documents = load_markdown_documents()
    return tuple(chunk_markdown_documents(documents, CHUNK_SIZE, CHUNK_OVERLAP))


def bm25_search(query: str, corpus: list[dict], top_k: int) -> list[dict]:
    query_terms = tokenize(query)
    if not query_terms or not corpus:
        return []

    tokenized_docs = [tokenize(doc["content"]) for doc in corpus]
    doc_count = len(tokenized_docs)
    avg_doc_len = sum(len(doc) for doc in tokenized_docs) / max(doc_count, 1)
    document_frequency: dict[str, int] = {}

    for doc_tokens in tokenized_docs:
        for token in set(doc_tokens):
            document_frequency[token] = document_frequency.get(token, 0) + 1

    k1 = 1.5
    b = 0.75
    scored: list[dict] = []

    for item, doc_tokens in zip(corpus, tokenized_docs):
        term_frequency: dict[str, int] = {}
        for token in doc_tokens:
            term_frequency[token] = term_frequency.get(token, 0) + 1

        score = 0.0
        doc_len = len(doc_tokens) or 1
        for term in query_terms:
            tf = term_frequency.get(term, 0)
            if tf == 0:
                continue

            df = document_frequency.get(term, 0)
            idf = math.log((doc_count - df + 0.5) / (df + 0.5) + 1)
            denominator = tf + k1 * (1 - b + b * doc_len / max(avg_doc_len, 1))
            score += idf * (tf * (k1 + 1)) / denominator

        if score > 0:
            scored.append({**item, "score": float(score)})

    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]


def lexical_overlap_score(query: str, text: str) -> float:
    query_terms = set(tokenize(query))
    if not query_terms:
        return 0.0
    text_terms = set(tokenize(text))
    return len(query_terms & text_terms) / len(query_terms)


def citation_label(metadata: dict) -> str:
    source = metadata.get("title") or metadata.get("source") or "Nguồn"
    year = metadata.get("year") or _extract_year(" ".join(str(v) for v in metadata.values()))
    return f"{source}, {year}"
