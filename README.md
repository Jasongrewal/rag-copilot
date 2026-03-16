# Document Q&A Copilot (RAG + Eval Harness)

A small, resume-friendly Retrieval-Augmented Generation project:

- Upload PDFs
- Ask questions
- Retrieve relevant passages
- Answer with citations like `Doc.pdf#p3`
- Evaluate retrieval quality with a regression-friendly harness

## Quickstart

```bash
cd "/Users/jasongrewal/Documents/Playground 2/rag-copilot"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the Streamlit URL, upload a PDF, then ask a question.

## Optional: LLM answers

Set an OpenAI key to enable LLM answers with citations:

```bash
export OPENAI_API_KEY="..."
export OPENAI_MODEL="gpt-4o-mini"  # optional
```

Without `OPENAI_API_KEY`, the app still works and shows the most relevant retrieved excerpts.

## Evaluation

Create evaluation cases in `data/eval_cases.jsonl`:

- `id`: string
- `question`: string
- `expected`: list of expected citations like `SomeDoc.pdf#p2` (optional)

Run:

```bash
python -m eval.eval_retrieval data/eval_cases.jsonl
```

Outputs `Recall@k` and `MRR` for retrieval.

Optional (requires `OPENAI_API_KEY`):

```bash
python -m eval.eval_answer_quality data/eval_cases.jsonl
```

Writes an answer-quality report with citation coverage/validity checks.

## Storage

- SQLite DB: `storage/rag.sqlite`
- TF-IDF index cache: `storage/index/`
