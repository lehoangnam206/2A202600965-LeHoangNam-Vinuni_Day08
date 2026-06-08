# Bài Tập Nhóm — Search Engine / RAG Chatbot

## Mục Tiêu

Sau khi hoàn thành bài cá nhân, nhóm ngồi lại để xây dựng **1 trong 2 sản phẩm**:

---

## Yêu cầu 1:  Sản phẩm nhóm RAG Chatbot

Xây dựng chatbot trả lời câu hỏi về pháp luật ma tuý và tin tức liên quan.

**Yêu cầu:**
- Giao diện chat (Streamlit / Gradio / Chainlit)
- Trả lời có citation (dựa trên Task 10)
- Hỗ trợ follow-up questions (conversation memory)
- Hiển thị source documents đã dùng

**Stack gợi ý:**
```
Chainlit/Streamlit → Retrieval (Task 9) → Generation (Task 10) → Display
```

---

## Yêu cầu 2: RAG Evaluation Pipeline

Sử dụng **1 trong 3 framework** sau để evaluate pipeline RAG của nhóm:

### Framework lựa chọn

| Framework | Cài đặt | Đặc điểm |
|-----------|---------|-----------|
| [DeepEval](https://github.com/confident-ai/deepeval) | `pip install deepeval` | Nhiều metric built-in, dễ integrate với pytest |
| [RAGAS](https://github.com/explodinggradients/ragas) | `pip install ragas` | Chuẩn industry cho RAG eval, 3 trục chính |
| [TruLens](https://github.com/truera/trulens) | `pip install trulens` | Dashboard UI, feedback functions mạnh |

### Yêu cầu Evaluation

1. **Tạo Golden Dataset** — tối thiểu 15 cặp Q&A (question, expected_answer, expected_context)
2. **Chạy evaluation** trên toàn bộ golden dataset với các metrics sau:
   - **Faithfulness** — câu trả lời có bám đúng context không?
   - **Answer Relevance** — câu trả lời có đúng câu hỏi không?
   - **Context Recall** — retriever có lấy đủ evidence không?
   - **Context Precision** — trong context lấy về, bao nhiêu % thực sự hữu ích?
3. **So sánh A/B** — chạy eval trên ít nhất 2 config khác nhau (ví dụ: có reranking vs không reranking, hoặc hybrid vs dense-only)
4. **Báo cáo** — bảng điểm + phân tích worst performers + đề xuất cải tiến

### Code mẫu — DeepEval

```python
from deepeval import evaluate
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRecallMetric,
    ContextualPrecisionMetric,
)
from deepeval.test_case import LLMTestCase

# Tạo test cases từ golden dataset
test_cases = []
for item in golden_dataset:
    result = rag_pipeline.generate_with_citation(item["question"])
    test_case = LLMTestCase(
        input=item["question"],
        actual_output=result["answer"],
        expected_output=item["expected_answer"],
        retrieval_context=[c["content"] for c in result["sources"]],
    )
    test_cases.append(test_case)

# Chạy evaluation
metrics = [
    FaithfulnessMetric(threshold=0.7),
    AnswerRelevancyMetric(threshold=0.7),
    ContextualRecallMetric(threshold=0.7),
    ContextualPrecisionMetric(threshold=0.7),
]

results = evaluate(test_cases, metrics)
```

### Code mẫu — RAGAS

```python
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
)
from datasets import Dataset

# Chuẩn bị data
eval_data = {
    "question": [],
    "answer": [],
    "contexts": [],
    "ground_truth": [],
}

for item in golden_dataset:
    result = rag_pipeline.generate_with_citation(item["question"])
    eval_data["question"].append(item["question"])
    eval_data["answer"].append(result["answer"])
    eval_data["contexts"].append([c["content"] for c in result["sources"]])
    eval_data["ground_truth"].append(item["expected_answer"])

dataset = Dataset.from_dict(eval_data)

# Chạy evaluation
result = evaluate(
    dataset,
    metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
)
print(result.to_pandas())
```

### Code mẫu — TruLens

```python
from trulens.apps.custom import TruCustomApp, instrument
from trulens.core import Feedback
from trulens.providers.openai import OpenAI as TruOpenAI

provider = TruOpenAI()

# Define feedback functions
f_faithfulness = Feedback(provider.groundedness_measure_with_cot_reasons).on_output()
f_relevance = Feedback(provider.relevance).on_input_output()
f_context_relevance = Feedback(provider.context_relevance).on_input()

# Wrap RAG pipeline
tru_rag = TruCustomApp(
    rag_pipeline,
    app_name="DrugLaw_RAG",
    feedbacks=[f_faithfulness, f_relevance, f_context_relevance],
)

# Run evaluation
with tru_rag as recording:
    for item in golden_dataset:
        rag_pipeline.generate_with_citation(item["question"])

# View dashboard
from trulens.dashboard import run_dashboard
run_dashboard()
```

### Deliverable Evaluation

- [x] File `group_project/evaluation/golden_dataset.json` — 17 cặp Q&A
- [x] File `group_project/evaluation/eval_pipeline.py` — script chạy evaluation
- [x] File `group_project/evaluation/results.md` — bảng điểm + phân tích
- [x] So sánh A/B 2 configs: `hybrid_rerank` và `hybrid_no_rerank`

---

## Yêu Cầu Chung

1. **Tích hợp pipeline** từ bài cá nhân của các thành viên
2. **Demo hoạt động được** trong buổi trình bày (chạy local hoặc deploy)
3. **Evaluation pipeline** chạy được và có báo cáo kết quả
4. **Code push lên repository** chung của nhóm
5. **README** mô tả kiến trúc và phân công (điền bên dưới)

---

## Sản Phẩm Đã Triển Khai

- **RAG Chatbot demo:** `group_project/app.py`
- **Evaluation pipeline:** `group_project/evaluation/eval_pipeline.py`
- **Golden dataset:** `group_project/evaluation/golden_dataset.json` gồm 17 cặp Q&A
- **Evaluation report:** `group_project/evaluation/results.md`
- **A/B configs:** `hybrid_rerank` vs `hybrid_no_rerank`

---

## Kiến Trúc Hệ Thống

```text
User
  │
  ├─ Streamlit Chat UI (group_project/app.py)
  │    ├─ conversation memory: dùng các lượt chat gần nhất
  │    └─ hiển thị answer + source documents
  │
  └─ RAG Pipeline
       ├─ Semantic search bằng hashing embedding
       ├─ Lexical search/BM25 local
       ├─ RRF merge + local reranking
       ├─ PageIndex fallback hoặc local fallback khi thiếu API
       ├─ Unified retrieve(top_k, use_reranking)
       └─ Generation có citation [Nguồn, Năm]

Evaluation
  │
  ├─ golden_dataset.json (17 Q&A)
  ├─ eval_pipeline.py
  │    ├─ Faithfulness
  │    ├─ Answer Relevance
  │    ├─ Context Recall
  │    └─ Context Precision
  └─ results.md: score table + A/B analysis + worst performers + recommendations
```

---

## Phân Công Công Việc

| Thành viên | MSSV | Nhiệm vụ | Trạng thái |
|-----------|------|----------|------------|
| Lê Hoàng Nam | 2A202600965 | **Tích hợp RAG pipeline cho nhóm:** nối retrieval pipeline với generation có citation, kiểm tra output trả lời đúng format `[Nguồn, Năm]`, xử lý trường hợp thiếu evidence. | Hoàn thành |
| Lê Trần Quốc Bảo | 2A202600596 | **Chatbot UI:** xây dựng Streamlit app `group_project/app.py`, giao diện chat, hiển thị lịch sử hội thoại và điều phối câu hỏi người dùng vào pipeline. | Hoàn thành |
| Đặng Ngọc Bách | 2A202600661 | **Conversation memory + source display:** hỗ trợ follow-up questions bằng các lượt chat gần nhất, hiển thị source documents, score và metadata sau mỗi câu trả lời. | Hoàn thành |
| Bùi Văn Thái | 2A202600674 | **RAG evaluation pipeline:** tạo golden dataset 17 Q&A, chạy 4 metrics Faithfulness, Answer Relevance, Context Recall, Context Precision trong `eval_pipeline.py`. | Hoàn thành |
| Đỗ Văn Hùng | 2A202600759 | **A/B comparison + báo cáo + demo:** so sánh `hybrid_rerank` với `hybrid_no_rerank`, viết `results.md`, cập nhật README nhóm và chuẩn bị kịch bản demo. | Hoàn thành |

### Nguyên Tắc Chia Việc

- Chỉ chia theo phạm vi **bài nhóm**: chatbot, tích hợp pipeline, memory/source display, evaluation, A/B report và demo.
- Mỗi thành viên sở hữu một deliverable nhóm có thể kiểm chứng được trong `group_project/`.
- Thành viên 5 chịu trách nhiệm tổng hợp cuối, nhưng các thành viên còn lại phải tự chạy phần nhóm mình phụ trách trước khi merge.
- Khi thay tên thật/MSSV, giữ nguyên nhiệm vụ để báo cáo phân công vẫn cân bằng.

### Quy Ước Repository

```text
main
├─ data/
│  ├─ landing/          # dữ liệu đầu vào đã chuẩn bị
│  └─ standardized/     # markdown dùng cho RAG nhóm
├─ src/                 # pipeline RAG được nhóm tích hợp lại
├─ group_project/
│  ├─ app.py            # chatbot demo
│  ├─ README.md         # kiến trúc + phân công + hướng dẫn chạy
│  └─ evaluation/
│     ├─ golden_dataset.json
│     ├─ eval_pipeline.py
│     └─ results.md
└─ tests/
   └─ test_individual.py
```

Commit gợi ý:

```bash
git add data src group_project tests requirements.txt .env.example
git commit -m "Complete group RAG chatbot and evaluation pipeline"
```

---

## Hướng Dẫn Chạy

```bash
# Cài đặt dependencies
pip install -r requirements.txt

# Chạy chatbot demo
streamlit run group_project/app.py

# Chạy evaluation pipeline và sinh report
python group_project/evaluation/eval_pipeline.py
```

### Kết Quả Evaluation Hiện Tại

Kết quả mới nhất nằm ở `group_project/evaluation/results.md`.

| Config | Mô tả |
|--------|------|
| `hybrid_rerank` | semantic + lexical, merge bằng RRF, sau đó reranking |
| `hybrid_no_rerank` | semantic + lexical, merge bằng RRF, không reranking |

Report đã bao gồm bảng điểm 4 metrics, phân tích A/B, bottom 3 worst performers và đề xuất cải tiến.

---

## Lưu ý: Hãy giữ lại repo này nếu như bạn học track 3 giai đoạn 2, chúng ta sẽ phát triển tiếp dự án lên knowledge graph để khắc phục các câu hỏi hóc búa khi có các câu hỏi khó.
