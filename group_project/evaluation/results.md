# RAG Evaluation Results

## Framework sử dụng

DeepEval-style local evaluator. Pipeline giữ đúng 4 trục metric của DeepEval/RAGAS (Faithfulness, Answer Relevance, Context Recall, Context Precision) nhưng dùng scorer deterministic để chạy được offline trong buổi demo.

---

## Overall Scores

| Metric | Config A (hybrid + rerank) | Config B (hybrid no-rerank) | Δ |
|--------|-----------------------------|-----------------------------|---|
| Faithfulness | 0.953 | 0.970 | -0.017 |
| Answer Relevance | 0.765 | 0.716 | +0.049 |
| Context Recall | 0.963 | 0.949 | +0.015 |
| Context Precision | 0.953 | 0.918 | +0.035 |
| Average | 0.909 | 0.888 | +0.021 |

---

## A/B Comparison Analysis

**Config A:**
Semantic search + lexical BM25, merge bằng RRF, sau đó local reranking.

**Config B:**
Semantic search + lexical BM25, merge bằng RRF, không reranking.

**Kết luận:**
Config A có điểm trung bình cao hơn trên golden dataset hiện tại. Reranking giúp ưu tiên chunk có nhiều overlap với câu hỏi và giảm nhiễu ở top results; no-rerank vẫn hữu ích làm baseline vì nhanh và ít bước hơn.

---

## Worst Performers (Bottom 3)

| # | Question | Faithfulness | Relevance | Recall | Failure Stage | Root Cause |
|---|----------|--------------|-----------|--------|---------------|------------|
| 1 | Bài viết về Diệp Lâm Anh nhấn mạnh điều gì về tin đồn nghệ sĩ dùng chất cấm? | 1.000 | 0.441 | 0.941 | Generation | Answer extraction chưa gom đủ ý từ expected answer. |
| 2 | Diệp Lâm Anh phản hồi tin đồn bị bắt vì liên quan ma túy như thế nào? | 1.000 | 0.529 | 0.892 | Generation | Case khó hoặc expected answer yêu cầu tổng hợp nhiều chunk. |
| 3 | Bình Gold được cơ quan chức năng xác định là ai trong vụ lái xe dương tính ma túy? | 1.000 | 0.562 | 0.951 | Generation | Case khó hoặc expected answer yêu cầu tổng hợp nhiều chunk. |

---

## Recommendations

### Cải tiến 1
**Action:** Bổ sung đúng văn bản pháp luật ma túy vào `data/landing/legal` và convert lại sang markdown.
**Expected impact:** Tăng context recall cho nhóm câu hỏi pháp luật, không chỉ tin tức.

### Cải tiến 2
**Action:** Làm sạch boilerplate từ trang báo trước khi chunking (login, thanh toán, footer).
**Expected impact:** Tăng context precision vì retriever ít lấy chunk nhiễu.

### Cải tiến 3
**Action:** Thay local overlap reranker bằng cross-encoder multilingual hoặc Jina reranker khi có API key.
**Expected impact:** Tăng answer relevance và giảm worst performers ở câu hỏi cần tổng hợp nhiều chi tiết.

### Cải tiến 4
**Action:** Chạy thêm LLM-as-a-judge bằng DeepEval thật khi môi trường có dependency và ngân sách API.
**Expected impact:** Faithfulness được đánh giá ngữ nghĩa tốt hơn token-overlap deterministic scorer.
