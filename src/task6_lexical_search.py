"""
Task 6 — Lexical Search Module (BM25).

Mặc định sử dụng BM25. Nếu dùng phương pháp khác (TF-IDF, Elasticsearch,
Weaviate BM25 built-in), hãy giải thích cơ chế trong buổi demo → +5 bonus.

Cài đặt:
    pip install rank-bm25

BM25 hoạt động thế nào:
    - Term Frequency (TF): từ xuất hiện nhiều trong document → điểm cao
    - Inverse Document Frequency (IDF): từ hiếm → quan trọng hơn
    - Document length normalization: document dài không bị ưu tiên quá mức
    - Formula: score(q,d) = Σ IDF(qi) * (tf(qi,d) * (k1+1)) / (tf(qi,d) + k1*(1-b+b*|d|/avgdl))
    - k1=1.5 (term saturation), b=0.75 (length normalization)
"""

from .local_retrieval_utils import bm25_search, get_local_chunks, tokenize

# Corpus được build từ markdown đã chuẩn hóa; không cần vector store ngoài.
CORPUS: list[dict] = []


def build_bm25_index(corpus: list[dict]):
    """
    Xây dựng BM25 index từ corpus.

    Args:
        corpus: List of {'content': str, 'metadata': dict}
    """
    try:
        from rank_bm25 import BM25Okapi

        return BM25Okapi([tokenize(doc["content"]) for doc in corpus])
    except Exception:
        # Fallback marker; lexical_search uses local BM25 implementation below.
        return {"corpus_size": len(corpus), "backend": "local_bm25"}


def lexical_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Tìm kiếm từ khóa sử dụng BM25.

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả tối đa

    Returns:
        List of {
            'content': str,
            'score': float,      # BM25 score
            'metadata': dict
        }
        Sorted by score descending.
    """
    corpus = CORPUS or list(get_local_chunks())
    if not corpus:
        return []

    try:
        from rank_bm25 import BM25Okapi

        bm25 = BM25Okapi([tokenize(doc["content"]) for doc in corpus])
        scores = bm25.get_scores(tokenize(query))
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
        return [
            {
                "content": corpus[index]["content"],
                "score": float(score),
                "metadata": corpus[index]["metadata"],
            }
            for index, score in ranked[:top_k]
            if score > 0
        ]
    except Exception:
        return bm25_search(query, corpus, top_k)


if __name__ == "__main__":
    # Test
    results = lexical_search("Điều 248 tàng trữ trái phép chất ma tuý", top_k=5)
    for r in results:
        print(f"[{r['score']:.3f}] {r['content'][:100]}...")
