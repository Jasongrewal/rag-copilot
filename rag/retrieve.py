import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .store import Chunk


@dataclass(frozen=True)
class RetrievalResult:
  chunk: Chunk
  score: float


def default_index_dir() -> str:
  root = Path(__file__).resolve().parents[1]
  return str(root / "storage" / "index")


def _fingerprint(chunks: Sequence[Chunk]) -> str:
  h = hashlib.sha256()
  for c in chunks:
    h.update(c.id.encode("utf-8"))
    h.update(b"|")
    h.update(str(len(c.text)).encode("utf-8"))
    h.update(b"\n")
  return h.hexdigest()


def build_or_load_index(
  chunks: Sequence[Chunk],
  *,
  index_dir: Optional[str] = None,
  force_rebuild: bool = False,
):
  index_dir = index_dir or os.environ.get("RAG_INDEX_DIR") or default_index_dir()
  d = Path(index_dir)
  d.mkdir(parents=True, exist_ok=True)

  fp_path = d / "fingerprint.txt"
  vec_path = d / "tfidf_vectorizer.joblib"
  mat_path = d / "tfidf_matrix_csr.joblib"

  fp = _fingerprint(chunks)

  if not force_rebuild and fp_path.exists() and vec_path.exists() and mat_path.exists():
    try:
      if fp_path.read_text().strip() == fp:
        vectorizer = joblib.load(str(vec_path))
        matrix = joblib.load(str(mat_path))
        return vectorizer, matrix
    except Exception:
      pass

  texts = [c.text for c in chunks]
  vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_df=0.95,
    min_df=1,
  )
  matrix = vectorizer.fit_transform(texts).astype(np.float32)

  joblib.dump(vectorizer, str(vec_path))
  joblib.dump(matrix, str(mat_path))
  fp_path.write_text(fp)

  return vectorizer, matrix


def cosine_top_k(vectorizer: TfidfVectorizer, matrix, chunks: Sequence[Chunk], query: str, k: int) -> List[RetrievalResult]:
  if not chunks:
    return []

  qv = vectorizer.transform([query])
  q_dense = qv.toarray()
  q_norm = float(np.linalg.norm(q_dense))
  if q_norm == 0:
    return []

  dot = (matrix @ qv.T).toarray().ravel()
  doc_norms = np.sqrt((matrix.multiply(matrix)).sum(axis=1)).A1

  denom = doc_norms * q_norm
  denom[denom == 0] = 1.0
  sims = dot / denom

  top_idx = np.argsort(-sims)[: max(1, int(k))]
  results: List[RetrievalResult] = []
  for idx in top_idx:
    score = float(sims[int(idx)])
    if score <= 0:
      continue
    results.append(RetrievalResult(chunk=chunks[int(idx)], score=score))
  return results


def format_citations(results: Sequence[RetrievalResult]) -> List[str]:
  cites = [f"{r.chunk.doc_name}#p{r.chunk.page}" for r in results]
  seen = set()
  out = []
  for c in cites:
    if c in seen:
      continue
    seen.add(c)
    out.append(c)
  return out
