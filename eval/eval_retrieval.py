import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from rag.retrieve import build_or_load_index, cosine_top_k
from rag.store import connect, init_db, iter_chunks


@dataclass(frozen=True)
class Case:
  id: str
  question: str
  expected: List[str]


def load_cases(path: Path) -> List[Case]:
  cases: List[Case] = []
  for line in path.read_text().splitlines():
    line = line.strip()
    if not line:
      continue
    obj = json.loads(line)
    cases.append(Case(id=obj["id"], question=obj["question"], expected=obj.get("expected", [])))
  return cases


def hit_at_k(results, expected: List[str]) -> bool:
  got = [f"{r.chunk.doc_name}#p{r.chunk.page}" for r in results]
  exp = set(expected)
  return any(g in exp for g in got)


def reciprocal_rank(results, expected: List[str]) -> float:
  exp = set(expected)
  for i, r in enumerate(results, start=1):
    g = f"{r.chunk.doc_name}#p{r.chunk.page}"
    if g in exp:
      return 1.0 / i
  return 0.0


def main() -> int:
  if len(sys.argv) < 2:
    print("Usage: python -m eval.eval_retrieval data/eval_cases.jsonl")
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

  ks = [1, 3, 5]
  recalls: Dict[int, float] = {k: 0.0 for k in ks}
  mrrs: List[float] = []
  per_case = []
  scored_cases = 0

  for c in cases:
    results = cosine_top_k(vectorizer, matrix, chunks, c.question, k=max(ks))
    if not c.expected:
      per_case.append({"id": c.id, "skipped": True})
      continue

    scored_cases += 1
    case_hits = {}
    for k in ks:
      ok = hit_at_k(results[:k], c.expected)
      recalls[k] += 1.0 if ok else 0.0
      case_hits[f"hit@{k}"] = bool(ok)
    rr = reciprocal_rank(results, c.expected)
    mrrs.append(rr)
    per_case.append({"id": c.id, "skipped": False, **case_hits, "rr": rr})

  n = max(1, scored_cases)
  metrics = {f"recall@{k}": recalls[k] / n for k in ks}
  metrics["mrr"] = (sum(mrrs) / n) if mrrs else 0.0

  for k in ks:
    print(f"Recall@{k}: {metrics[f'recall@{k}']:.3f}")
  print(f"MRR: {metrics['mrr']:.3f}")
  if scored_cases == 0:
    print("Note: no eval cases included expected citations; metrics are based on 0 scored cases.")

  report = {
    "cases_total": len(cases),
    "cases_scored": scored_cases,
    "metrics": metrics,
    "per_case": per_case,
  }

  reports_dir = Path(os.environ.get("RAG_REPORTS_DIR", "storage/reports"))
  reports_dir.mkdir(parents=True, exist_ok=True)
  out_path = reports_dir / "retrieval_report.json"
  out_path.write_text(json.dumps(report, indent=2))
  print(f"Wrote report: {out_path}")

  return 0


if __name__ == "__main__":
  raise SystemExit(main())
