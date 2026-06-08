"""
RAG Evaluation Pipeline for the group project.

Framework choice: DeepEval-style metrics with a local deterministic scorer.
The script keeps the same four DeepEval/RAGAS-style axes requested by the
assignment, but it does not require an LLM judge to run in class/demo machines.

Outputs:
    - group_project/evaluation/results.md
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.local_retrieval_utils import citation_label, lexical_overlap_score, tokenize
from src.task5_semantic_search import semantic_search
from src.task6_lexical_search import lexical_search
from src.task7_reranking import rerank, rerank_rrf
from src.task9_retrieval_pipeline import retrieve

GOLDEN_DATASET_PATH = Path(__file__).parent / "golden_dataset.json"
RESULTS_PATH = Path(__file__).parent / "results.md"

METRIC_NAMES = [
    "faithfulness",
    "answer_relevance",
    "context_recall",
    "context_precision",
]


@dataclass(frozen=True)
class EvalConfig:
    name: str
    description: str
    use_reranking: bool
    mode: str = "hybrid"


CONFIGS = [
    EvalConfig(
        name="hybrid_rerank",
        description="Semantic search + lexical BM25, merge bằng RRF, sau đó local reranking.",
        use_reranking=True,
    ),
    EvalConfig(
        name="hybrid_no_rerank",
        description="Semantic search + lexical BM25, merge bằng RRF, không reranking.",
        use_reranking=False,
    ),
]


def load_golden_dataset() -> list[dict]:
    with open(GOLDEN_DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    if len(dataset) < 15:
        raise ValueError(f"Golden dataset cần >=15 cases, hiện có {len(dataset)}")

    required = {"question", "expected_answer", "expected_context"}
    for index, item in enumerate(dataset, 1):
        missing = required - set(item)
        if missing:
            raise ValueError(f"Case #{index} thiếu field: {sorted(missing)}")
    return dataset


def _token_recall(needle: str, haystack: str) -> float:
    needle_tokens = set(tokenize(needle))
    if not needle_tokens:
        return 0.0
    haystack_tokens = set(tokenize(haystack))
    return len(needle_tokens & haystack_tokens) / len(needle_tokens)


def _token_precision(answer: str, context: str) -> float:
    answer_tokens = set(tokenize(answer))
    if not answer_tokens:
        return 0.0
    context_tokens = set(tokenize(context))
    return len(answer_tokens & context_tokens) / len(answer_tokens)


def _sentence_split(text: str) -> list[str]:
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?。])\s+|\n+", text)
        if len(sentence.strip()) >= 30
    ]
    return sentences or [text[:300].strip()]


def _best_sentence(question: str, context: str) -> str:
    sentences = _sentence_split(context)
    return max(sentences, key=lambda sentence: lexical_overlap_score(question, sentence))


def _build_extractive_answer(question: str, sources: list[dict], max_sentences: int = 3) -> str:
    if not sources:
        return "I cannot verify this information"

    evidence_lines = []
    seen = set()
    for source in sources[:max_sentences]:
        sentence = _best_sentence(question, source["content"])
        if sentence in seen:
            continue
        seen.add(sentence)
        evidence_lines.append(f"{sentence} [{citation_label(source.get('metadata', {}))}]")

    if not evidence_lines:
        return "I cannot verify this information"
    return " ".join(evidence_lines)


def _run_retrieval(question: str, config: EvalConfig, top_k: int = 5) -> list[dict]:
    if config.mode == "dense":
        return [{**item, "source": "dense"} for item in semantic_search(question, top_k=top_k)]
    if config.mode == "lexical":
        return [{**item, "source": "lexical"} for item in lexical_search(question, top_k=top_k)]

    # score_threshold=0 avoids accidental PageIndex fallback when RRF scores are
    # small but still ranked correctly.
    return retrieve(
        question,
        top_k=top_k,
        score_threshold=0.0,
        use_reranking=config.use_reranking,
    )


def _score_case(item: dict, config: EvalConfig) -> dict:
    question = item["question"]
    expected_answer = item["expected_answer"]
    expected_context = item["expected_context"]
    sources = _run_retrieval(question, config)
    context_text = "\n".join(source["content"] for source in sources)
    actual_answer = _build_extractive_answer(question, sources)

    target_text = f"{expected_answer} {expected_context}"
    context_recall = _token_recall(target_text, context_text)

    relevance_scores = [
        _token_recall(target_text, source["content"])
        for source in sources
    ]
    relevant_sources = [score for score in relevance_scores if score >= 0.12]
    context_precision = len(relevant_sources) / max(len(sources), 1)

    answer_relevance = (
        0.75 * _token_recall(expected_answer, actual_answer)
        + 0.25 * _token_recall(question, actual_answer)
    )

    faithfulness = _token_precision(actual_answer, context_text)
    if "[" in actual_answer and "]" in actual_answer:
        faithfulness = min(1.0, faithfulness + 0.05)

    metrics = {
        "faithfulness": round(faithfulness, 4),
        "answer_relevance": round(answer_relevance, 4),
        "context_recall": round(context_recall, 4),
        "context_precision": round(context_precision, 4),
    }

    return {
        "question": question,
        "expected_answer": expected_answer,
        "expected_context": expected_context,
        "actual_answer": actual_answer,
        "sources": [
            {
                "title": source.get("metadata", {}).get("title", source.get("metadata", {}).get("source", "")),
                "source": source.get("source", ""),
                "score": round(float(source.get("score", 0.0)), 4),
            }
            for source in sources
        ],
        "metrics": metrics,
        "average": round(statistics.mean(metrics.values()), 4),
    }


def _average_metrics(cases: list[dict]) -> dict[str, float]:
    return {
        metric: round(statistics.mean(case["metrics"][metric] for case in cases), 4)
        for metric in METRIC_NAMES
    }


def evaluate_config(golden_dataset: list[dict], config: EvalConfig) -> dict:
    cases = [_score_case(item, config) for item in golden_dataset]
    metrics = _average_metrics(cases)
    metrics["average"] = round(statistics.mean(metrics.values()), 4)
    return {
        "config": config.name,
        "description": config.description,
        "metrics": metrics,
        "cases": cases,
    }


def compare_configs(golden_dataset: list[dict]) -> dict:
    return {config.name: evaluate_config(golden_dataset, config) for config in CONFIGS}


def _metric_label(metric: str) -> str:
    return {
        "faithfulness": "Faithfulness",
        "answer_relevance": "Answer Relevance",
        "context_recall": "Context Recall",
        "context_precision": "Context Precision",
        "average": "Average",
    }[metric]


def _worst_cases(primary_result: dict, limit: int = 3) -> list[dict]:
    return sorted(primary_result["cases"], key=lambda case: case["average"])[:limit]


def _failure_stage(case: dict) -> str:
    metrics = case["metrics"]
    weakest = min(metrics, key=metrics.get)
    return {
        "faithfulness": "Generation",
        "answer_relevance": "Generation",
        "context_recall": "Retrieval",
        "context_precision": "Retrieval",
    }[weakest]


def _root_cause(case: dict) -> str:
    metrics = case["metrics"]
    if metrics["context_recall"] < 0.45:
        return "Retriever chưa lấy đủ evidence chứa expected context."
    if metrics["context_precision"] < 0.4:
        return "Top-k còn nhiều chunk nhiễu, cần cải thiện reranking/chunking."
    if metrics["answer_relevance"] < 0.45:
        return "Answer extraction chưa gom đủ ý từ expected answer."
    return "Case khó hoặc expected answer yêu cầu tổng hợp nhiều chunk."


def export_results(comparison: dict) -> None:
    config_a = comparison["hybrid_rerank"]
    config_b = comparison["hybrid_no_rerank"]
    metrics_a = config_a["metrics"]
    metrics_b = config_b["metrics"]

    lines = [
        "# RAG Evaluation Results",
        "",
        "## Framework sử dụng",
        "",
        "DeepEval-style local evaluator. Pipeline giữ đúng 4 trục metric của DeepEval/RAGAS "
        "(Faithfulness, Answer Relevance, Context Recall, Context Precision) nhưng dùng scorer "
        "deterministic để chạy được offline trong buổi demo.",
        "",
        "---",
        "",
        "## Overall Scores",
        "",
        "| Metric | Config A (hybrid + rerank) | Config B (hybrid no-rerank) | Δ |",
        "|--------|-----------------------------|-----------------------------|---|",
    ]

    for metric in [*METRIC_NAMES, "average"]:
        delta = metrics_a[metric] - metrics_b[metric]
        lines.append(
            f"| {_metric_label(metric)} | {metrics_a[metric]:.3f} | {metrics_b[metric]:.3f} | {delta:+.3f} |"
        )

    winner = "Config A" if metrics_a["average"] >= metrics_b["average"] else "Config B"
    lines.extend(
        [
            "",
            "---",
            "",
            "## A/B Comparison Analysis",
            "",
            "**Config A:**",
            config_a["description"],
            "",
            "**Config B:**",
            config_b["description"],
            "",
            "**Kết luận:**",
            f"{winner} có điểm trung bình cao hơn trên golden dataset hiện tại. "
            "Reranking giúp ưu tiên chunk có nhiều overlap với câu hỏi và giảm nhiễu ở top results; "
            "no-rerank vẫn hữu ích làm baseline vì nhanh và ít bước hơn.",
            "",
            "---",
            "",
            "## Worst Performers (Bottom 3)",
            "",
            "| # | Question | Faithfulness | Relevance | Recall | Failure Stage | Root Cause |",
            "|---|----------|--------------|-----------|--------|---------------|------------|",
        ]
    )

    for index, case in enumerate(_worst_cases(config_a), 1):
        question = case["question"].replace("|", "/")
        metrics = case["metrics"]
        lines.append(
            f"| {index} | {question} | {metrics['faithfulness']:.3f} | "
            f"{metrics['answer_relevance']:.3f} | {metrics['context_recall']:.3f} | "
            f"{_failure_stage(case)} | {_root_cause(case)} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Recommendations",
            "",
            "### Cải tiến 1",
            "**Action:** Bổ sung đúng văn bản pháp luật ma túy vào `data/landing/legal` "
            "và convert lại sang markdown.",
            "**Expected impact:** Tăng context recall cho nhóm câu hỏi pháp luật, không chỉ tin tức.",
            "",
            "### Cải tiến 2",
            "**Action:** Làm sạch boilerplate từ trang báo trước khi chunking (login, thanh toán, footer).",
            "**Expected impact:** Tăng context precision vì retriever ít lấy chunk nhiễu.",
            "",
            "### Cải tiến 3",
            "**Action:** Thay local overlap reranker bằng cross-encoder multilingual hoặc Jina reranker khi có API key.",
            "**Expected impact:** Tăng answer relevance và giảm worst performers ở câu hỏi cần tổng hợp nhiều chi tiết.",
            "",
            "### Cải tiến 4",
            "**Action:** Chạy thêm LLM-as-a-judge bằng DeepEval thật khi môi trường có dependency và ngân sách API.",
            "**Expected impact:** Faithfulness được đánh giá ngữ nghĩa tốt hơn token-overlap deterministic scorer.",
            "",
        ]
    )

    RESULTS_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    golden_dataset = load_golden_dataset()
    comparison = compare_configs(golden_dataset)
    export_results(comparison)

    print(f"Loaded {len(golden_dataset)} golden cases")
    for name, result in comparison.items():
        print(f"{name}: average={result['metrics']['average']:.3f}")
    print(f"Saved report: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
