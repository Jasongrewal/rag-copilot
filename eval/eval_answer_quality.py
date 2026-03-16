import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from rag.answer import answer_question, extract_citations, validate_cited_answer
from rag.retrieve import build_or_load_index, cosine_top_k
from rag.store import connect, init_db, iter_chunks


@dataclass(frozen=True)
class Case:
  id: str
  question: str


def load_cases(path: Path) -> List[Case]:
  cases: List[Case] = []
  for line in path.read_text().splitlines():
    line = line.strip()
    if not line:
      continue
    obj = json.loads(line)
    cases.append(Case(id=obj["id"], question=obj["question"]))
  return cases


def sentence_citation_coverage(answer: str) -> float:
  # Simple proxy: fraction of sentences that include at least one [doc#pX] citation.
  import re
  parts = re.split(r"(?<=[.!?])\s+", (answer or "").strip())
  sentences = [p.strip() for p in parts if p and p.strip()]
  if not sentences:
    return 0.0
  cited = 0
  for s in sentences:
    if extract_citations(s):
      cited += 1
  return cited / len(sentences)


def main() -> int:
  if len(sys.argv) < 2:
    print("Usage: python -m eval.eval_answer_quality data/eval_cases.jsonl")
    return 2

  cases_path = Path(sys.argv[1])
  cases = load_cases(cases_path)

  conn = connect()
  init_db(conn)
  chunks = list(iter_chunks(conn))
  if not chunks:
    print("No chunks in DB. Run the app and upload PDFs first.")
    return 1

  vectorizer, matrix = build_or_load_index(chunks)

  if not os.environ.get("OPENAI_API_KEY"):
    print("OPENAI_API_KEY not set. This script evaluates citation coverage/validity on LLM answers; set a key to run it.")
    return 1

  top_k = int(os.environ.get("RAG_EVAL_TOP_K", "5"))
  model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

  rows = []
  coverages = []
  invalid = 0

  for c in cases:
    results = cosine_top_k(vectorizer, matrix, chunks, c.question, k=top_k)
    ans = answer_question(c.question, results, model=model)
    issues = validate_cited_answer(ans.answer, ans.citations)
    cov = sentence_citation_coverage(ans.answer)
    coverages.append(cov)
    if issues:
      invalid += 1

    rows.append({
      "id": c.id,
      "question": c.question,
      "citation_coverage": cov,
      "issues": issues,
      "citations": ans.citations,
      "answer": ans.answer,
    })

  report = {
    "cases": len(cases),
    "invalid_answers": invalid,
    "avg_citation_coverage": (sum(coverages) / len(coverages)) if coverages else 0.0,
  }

  reports_dir = Path(os.environ.get("RAG_REPORTS_DIR", "storage/reports"))
  reports_dir.mkdir(parents=True, exist_ok=True)
  out_path = reports_dir / "answer_quality_report.json"
  out_path.write_text(json.dumps({"report": report, "rows": rows}, indent=2))
  print(json.dumps(report, indent=2))
  print(f"Wrote report: {out_path}")

  return 0


if __name__ == "__main__":
  raise SystemExit(main())
