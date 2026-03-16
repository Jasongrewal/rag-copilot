import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


@dataclass(frozen=True)
class Chunk:
  id: str
  doc_id: str
  doc_name: str
  page: int
  text: str


def default_db_path() -> str:
  root = Path(__file__).resolve().parents[1]
  return str(root / "storage" / "rag.sqlite")


def connect(db_path: Optional[str] = None) -> sqlite3.Connection:
  path = db_path or os.environ.get("RAG_DB_PATH") or default_db_path()
  Path(path).parent.mkdir(parents=True, exist_ok=True)
  conn = sqlite3.connect(path)
  conn.row_factory = sqlite3.Row
  conn.execute("PRAGMA journal_mode=WAL")
  conn.execute("PRAGMA foreign_keys=ON")
  return conn


def init_db(conn: sqlite3.Connection) -> None:
  conn.executescript(
    """
    CREATE TABLE IF NOT EXISTS documents (
      id TEXT PRIMARY KEY,
      name TEXT NOT NULL,
      sha256 TEXT NOT NULL,
      created_at TEXT NOT NULL DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS chunks (
      id TEXT PRIMARY KEY,
      doc_id TEXT NOT NULL,
      doc_name TEXT NOT NULL,
      page INTEGER NOT NULL,
      text TEXT NOT NULL,
      created_at TEXT NOT NULL DEFAULT (datetime('now')),
      FOREIGN KEY(doc_id) REFERENCES documents(id) ON DELETE CASCADE
    );

    CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
    """
  )
  conn.commit()


def upsert_document(conn: sqlite3.Connection, doc_id: str, name: str, sha256: str) -> None:
  conn.execute(
    """
    INSERT INTO documents (id, name, sha256)
    VALUES (?, ?, ?)
    ON CONFLICT(id) DO UPDATE SET
      name=excluded.name,
      sha256=excluded.sha256;
    """,
    (doc_id, name, sha256),
  )
  conn.commit()


def delete_document(conn: sqlite3.Connection, doc_id: str) -> None:
  conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))
  conn.commit()


def replace_chunks(conn: sqlite3.Connection, doc_id: str, chunks: Iterable[Chunk]) -> None:
  conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
  conn.executemany(
    "INSERT INTO chunks (id, doc_id, doc_name, page, text) VALUES (?, ?, ?, ?, ?)",
    [(c.id, c.doc_id, c.doc_name, c.page, c.text) for c in chunks],
  )
  conn.commit()


def list_documents(conn: sqlite3.Connection):
  cur = conn.execute("SELECT id, name, sha256, created_at FROM documents ORDER BY created_at DESC")
  return [dict(r) for r in cur.fetchall()]


def iter_chunks(conn: sqlite3.Connection) -> Iterable[Chunk]:
  cur = conn.execute("SELECT id, doc_id, doc_name, page, text FROM chunks ORDER BY created_at ASC")
  for r in cur.fetchall():
    yield Chunk(id=r["id"], doc_id=r["doc_id"], doc_name=r["doc_name"], page=int(r["page"]), text=r["text"])


def chunk_count(conn: sqlite3.Connection) -> int:
  return int(conn.execute("SELECT COUNT(1) FROM chunks").fetchone()[0])
