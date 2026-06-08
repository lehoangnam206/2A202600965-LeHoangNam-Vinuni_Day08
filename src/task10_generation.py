"""
Task 10 — Generation Có Citation.

Hướng dẫn:
    1. Chọn top_k, top_p phù hợp (giải thích lý do)
    2. Sắp xếp lại chunks sau reranking để tránh "lost in the middle"
    3. Inject context vào prompt
    4. Yêu cầu LLM trả lời có citation
    5. Nếu không đủ evidence → "I cannot verify this information"
"""

import os
import re
from pathlib import Path
from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_DIR / ".env", override=False)
load_dotenv(PROJECT_DIR / ".env.example", override=False)

from .local_retrieval_utils import citation_label, lexical_overlap_score
from .task9_retrieval_pipeline import retrieve


# =============================================================================
# CONFIGURATION — Giải thích lựa chọn
# =============================================================================

# top_k: Số chunks đưa vào context
# Chọn 5 vì: đủ evidence mà không quá dài gây lost in the middle
TOP_K = 5

# top_p (nucleus sampling): Xác suất tích luỹ cho token generation
# Chọn 0.9 vì: đủ diverse nhưng không quá random
TOP_P = 0.9

# temperature: Độ ngẫu nhiên của output
# Chọn 0.3 vì: RAG cần factual, ít sáng tạo
TEMPERATURE = 0.3


def _env_value(*names: str, default: str = "") -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return default


def _chat_model_name() -> str:
    model = _env_value("OPENAI_MODEL", "MODEL", default="gpt-4o-mini")
    if "embedding" in model.lower():
        return "gpt-4o-mini"
    return model


# =============================================================================
# SYSTEM PROMPT
# =============================================================================

SYSTEM_PROMPT = """Answer the following question comprehensively in Vietnamese.
For every statement of fact or claim, immediately insert a citation using the
provided citation label format [Nguồn, Năm], for example
[Báo Người Lao Động - Rapper Bình Gold dương tính ma túy, 2025].

If the information is not explicitly stated in the provided context or knowledge
base, state exactly 'I cannot verify this information' rather than guessing.

Rules:
- Only use information from the provided context
- Use the Citation Label shown for each document exactly as written
- Every factual claim MUST have a citation
- If context is insufficient, say so clearly
- Structure your answer with clear paragraphs"""


# =============================================================================
# DOCUMENT REORDERING (tránh lost in the middle)
# =============================================================================

def reorder_for_llm(chunks: list[dict]) -> list[dict]:
    """
    Sắp xếp chunks để tránh "lost in the middle" effect.

    LLM nhớ tốt thông tin ở ĐẦU và CUỐI prompt, quên thông tin ở GIỮA.
    Strategy: đặt chunks quan trọng nhất ở đầu và cuối, kém quan trọng ở giữa.

    Input order (by score):  [1, 2, 3, 4, 5]
    Output order:            [1, 3, 5, 4, 2]
    (best first, worst in middle, second-best last)

    Args:
        chunks: List sorted by score descending (from retrieval)

    Returns:
        List reordered để maximize LLM attention.
    """
    if len(chunks) <= 2:
        return chunks

    reordered = [chunks[i] for i in range(0, len(chunks), 2)]
    last_even_position = len(chunks) - 1 if len(chunks) % 2 == 0 else len(chunks) - 2
    reordered.extend(chunks[i] for i in range(last_even_position, 0, -2))
    return reordered


# =============================================================================
# CONTEXT FORMATTING
# =============================================================================

def format_context(chunks: list[dict]) -> str:
    """
    Format chunks thành context string cho prompt.
    Mỗi chunk có label source để LLM có thể cite.

    Args:
        chunks: List of {'content': str, 'metadata': dict, 'score': float}

    Returns:
        Formatted context string.
    """
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        metadata = chunk.get("metadata", {})
        source = metadata.get("source", f"Source {i}")
        doc_type = metadata.get("type", "unknown")
        title = metadata.get("title", source)
        citation = citation_label(metadata)
        context_parts.append(
            f"[Document {i} | Source: {source} | Title: {title} | Type: {doc_type}]\n"
            f"Citation Label: [{citation}]\n"
            f"{chunk['content']}\n"
        )
    return "\n---\n".join(context_parts)


def _best_sentence(query: str, content: str) -> str:
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?。])\s+|\n+", content)
        if len(sentence.strip()) > 30
    ]
    if not sentences:
        return content[:280].strip()

    best = max(sentences, key=lambda sentence: lexical_overlap_score(query, sentence))
    return best[:320].strip()


def _fallback_answer(query: str, chunks: list[dict]) -> str:
    if not chunks:
        return "I cannot verify this information"

    if max(lexical_overlap_score(query, chunk["content"]) for chunk in chunks) < 0.08:
        return "I cannot verify this information"

    evidence = []
    for chunk in chunks[:3]:
        sentence = _best_sentence(query, chunk["content"])
        label = citation_label(chunk.get("metadata", {}))
        if sentence:
            evidence.append(f"- {sentence} [{label}]")

    if not evidence:
        return "I cannot verify this information"

    return (
        "Dựa trên các nguồn đã thu thập, có các thông tin liên quan sau:\n"
        + "\n".join(evidence)
    )


# =============================================================================
# GENERATION
# =============================================================================

def generate_with_citation(query: str, top_k: int = TOP_K) -> dict:
    """
    End-to-end RAG generation có citation.

    Pipeline:
        1. Retrieve relevant chunks
        2. Reorder để tránh lost in the middle
        3. Format context với source labels
        4. Build prompt (system + context + query)
        5. Call LLM
        6. Return answer + sources

    Args:
        query: Câu hỏi của user

    Returns:
        {
            'answer': str,           # Câu trả lời có citation
            'sources': list[dict],   # Các chunks đã dùng
            'retrieval_source': str  # 'hybrid' hoặc 'pageindex'
        }
    """
    chunks = retrieve(query, top_k=top_k)
    reordered = reorder_for_llm(chunks)
    context = format_context(reordered)
    user_message = f"""Context:\n{context}\n\n---\n\nQuestion: {query}"""

    answer = ""
    api_key = _env_value("OPENAI_API_KEY")
    base_url = _env_value("OPENAI_BASE_URL", "base_url")
    if api_key and not api_key.startswith("sk-xxx"):
        try:
            from openai import OpenAI

            client_kwargs = {"api_key": api_key}
            if base_url:
                client_kwargs["base_url"] = base_url
            client = OpenAI(**client_kwargs)
            response = client.chat.completions.create(
                model=_chat_model_name(),
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=TEMPERATURE,
                top_p=TOP_P,
            )
            answer = response.choices[0].message.content or ""
        except Exception as exc:
            answer = f"{_fallback_answer(query, reordered)}\n\n(Ghi chú: OpenAI call lỗi: {exc})"

    if not answer:
        answer = _fallback_answer(query, reordered)

    return {
        "answer": answer,
        "sources": chunks,
        "retrieval_source": chunks[0].get("source", "hybrid") if chunks else "none",
    }


if __name__ == "__main__":
    test_queries = [
        "Hình phạt cho tội tàng trữ trái phép chất ma tuý theo pháp luật Việt Nam?",
        "Những nghệ sĩ nào đã bị bắt vì liên quan tới ma tuý?",
        "Quy trình cai nghiện bắt buộc theo Luật Phòng chống ma tuý 2021?",
    ]

    for q in test_queries:
        print(f"\n{'='*70}")
        print(f"Q: {q}")
        print("=" * 70)
        result = generate_with_citation(q)
        print(f"\nA: {result['answer']}")
        print(f"\n[Sources: {len(result['sources'])} chunks | via {result['retrieval_source']}]")
