import hashlib
import io
import re
import uuid
from dataclasses import dataclass
from typing import Iterable, List, Tuple

from pypdf import PdfReader

from .store import Chunk


@dataclass(frozen=True)
class IngestedDocument:
  doc_id: str
  name: str
  sha256: str
  chunks: List[Chunk]


_space_re = re.compile(r"[ \t]+")
_many_newlines_re = re.compile(r"\n{3,}")


def sha256_bytes(data: bytes) -> str:
  return hashlib.sha256(data).hexdigest()


def normalize_text(text: str, *, preserve_newlines: bool = False) -> str:
  text = text.replace("\u00a0", " ")
  if not preserve_newlines:
    return _space_re.sub(" ", text).strip()

  text = text.replace("\r\n", "\n").replace("\r", "\n")
  lines = [ _space_re.sub(" ", ln).strip() for ln in text.split("\n") ]
  text = "\n".join(lines)
  text = _many_newlines_re.sub("\n\n", text)
  return text.strip()


def chunk_text(text: str, *, chunk_chars: int = 900, overlap: int = 150) -> List[str]:
  if chunk_chars <= 0:
    raise ValueError("chunk_chars must be > 0")
  if overlap < 0 or overlap >= chunk_chars:
    raise ValueError("overlap must be >= 0 and < chunk_chars")

  # Keep paragraph breaks when chunking so citations tend to point to coherent passages.
  text = normalize_text(text, preserve_newlines=True)
  if not text:
    return []

  paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
  if not paragraphs:
    return []

  def split_long(s: str) -> List[str]:
    if len(s) <= chunk_chars:
      return [s]
    pieces: List[str] = []
    start = 0
    while start < len(s):
      end = min(len(s), start + chunk_chars)
      pieces.append(s[start:end])
      if end == len(s):
        break
      start = max(0, end - overlap)
    return pieces

  out: List[str] = []
  buf = ""
  for para in paragraphs:
    for para_piece in split_long(para):
      candidate = para_piece if not buf else f"{buf}\n\n{para_piece}"
      if len(candidate) <= chunk_chars:
        buf = candidate
        continue

      if buf:
        out.append(buf)
        tail = buf[-overlap:] if overlap > 0 else ""
        buf = f"{tail}\n\n{para_piece}".strip() if tail else para_piece
      else:
        out.append(para_piece)
        buf = ""

  if buf:
    out.append(buf)

  return out


def extract_pdf_pages(pdf_bytes: bytes) -> List[Tuple[int, str]]:
  reader = PdfReader(io.BytesIO(pdf_bytes))
  pages: List[Tuple[int, str]] = []
  for i, page in enumerate(reader.pages):
    try:
      raw = page.extract_text() or ""
    except Exception:
      raw = ""
    pages.append((i + 1, normalize_text(raw, preserve_newlines=True)))
  return pages


def ingest_pdf(pdf_bytes: bytes, filename: str) -> IngestedDocument:
  digest = sha256_bytes(pdf_bytes)
  doc_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{filename}:{digest}"))

  pages = extract_pdf_pages(pdf_bytes)
  chunks: List[Chunk] = []
  for page_num, page_text in pages:
    for piece in chunk_text(page_text):
      chunk_id = str(uuid.uuid4())
      chunks.append(
        Chunk(
          id=chunk_id,
          doc_id=doc_id,
          doc_name=filename,
          page=page_num,
          text=piece,
        )
      )

  return IngestedDocument(doc_id=doc_id, name=filename, sha256=digest, chunks=chunks)


def iter_supported_uploads(files) -> Iterable[Tuple[bytes, str]]:
  for f in files:
    name = getattr(f, "name", "") or "document.pdf"
    data = f.getvalue() if hasattr(f, "getvalue") else f.read()
    if not isinstance(data, (bytes, bytearray)):
      continue
    if name.lower().endswith(".pdf"):
      yield (bytes(data), name)
