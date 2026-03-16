import re
from dataclasses import dataclass
from typing import List

from .llm import chat_with_openai, has_openai_key
from .retrieve import RetrievalResult, format_citations


@dataclass(frozen=True)
class Answer:
  answer: str
  citations: List[str]
  used_context: List[str]
  warnings: List[str]


_citation_re = re.compile(r"\[([^\]\n]+?#p\d+)\]")


def extract_citations(text: str) -> List[str]:
  return [m.group(1) for m in _citation_re.finditer(text or "")]


def _split_sentences(text: str) -> List[str]:
  # Naive but good enough for enforcing "citation per sentence".
  parts = re.split(r"(?<=[.!?])\s+", (text or "").strip())
  return [p.strip() for p in parts if p and p.strip()]


def validate_cited_answer(answer: str, allowed_citations: List[str]) -> List[str]:
  allowed = set(allowed_citations)
  a = (answer or "").strip()
  if not a:
    return ["Empty answer."]

  low = a.lower()
  if "i don't know" in low or "i do not know" in low or "not in the context" in low:
    return []

  issues: List[str] = []
  sentences = _split_sentences(a)
  if not sentences:
    return ["Unable to split answer into sentences."]

  for s in sentences:
    if not re.search(r"[a-zA-Z0-9]{3,}", s):
      continue
    cites = extract_citations(s)
    if not cites:
      issues.append("Missing citation on at least one sentence.")
      break
    unknown = [c for c in cites if c not in allowed]
    if unknown:
      issues.append(f"Answer cited sources that were not retrieved: {', '.join(sorted(set(unknown)))}")
      break

  return issues


def _build_prompt(question: str, results: List[RetrievalResult]) -> str:
  blocks = []
  for r in results:
    cite = f"[{r.chunk.doc_name}#p{r.chunk.page}]"
    blocks.append(f"{cite}\n{r.chunk.text}")

  context = "\n\n---\n\n".join(blocks)
  return (
    "Question:\n"
    f"{question}\n\n"
    "Context (use this only):\n"
    f"{context}\n\n"
    "Instructions:\n"
    "- Answer using ONLY the context above.\n"
    "- If the answer is not in the context, say you don't know.\n"
    "- Add citations at the end of each sentence like [doc#pX].\n"
  )


def answer_question(question: str, results: List[RetrievalResult], *, model: str = "gpt-4o-mini") -> Answer:
  citations = format_citations(results)
  used_context = [f"[{r.chunk.doc_name}#p{r.chunk.page}] {r.chunk.text}" for r in results]

  if not results:
    return Answer(answer="No context found for that question.", citations=[], used_context=[], warnings=[])

  if has_openai_key():
    prompt = _build_prompt(question, results)
    resp = chat_with_openai(prompt, model=model)
    issues = validate_cited_answer(resp.text, citations)
    if issues:
      excerpt = used_context[0]
      fallback = (
        "I couldn't generate a fully citation-backed answer from the provided documents.\n\n"
        f"Top match: {excerpt}\n\n"
        "Try a more specific question or upload more relevant documents."
      )
      return Answer(answer=fallback, citations=citations, used_context=used_context, warnings=issues)

    return Answer(answer=resp.text, citations=citations, used_context=used_context, warnings=[])

  # Fallback: extractive response (no LLM key)
  excerpt = used_context[0]
  fallback = (
    "OPENAI_API_KEY not set. Showing the most relevant excerpt instead.\n\n"
    f"Top match: {excerpt}\n\n"
    "Set OPENAI_API_KEY to enable full answers with citations."
  )
  return Answer(answer=fallback, citations=citations, used_context=used_context, warnings=[])
