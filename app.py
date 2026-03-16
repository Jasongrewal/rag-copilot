import os
import html
import re
import streamlit as st

from rag.answer import answer_question
from rag.ingest import ingest_pdf, iter_supported_uploads
from rag.retrieve import build_or_load_index, cosine_top_k
from rag.store import connect, init_db, iter_chunks, list_documents, replace_chunks, upsert_document


st.set_page_config(page_title="Doc Q&A Copilot", page_icon="📄", layout="wide")

st.title("📄 Document Q&A Copilot")
st.caption("Upload PDFs, ask questions, get answers with citations. TF-IDF retrieval works offline; optional LLM answering via OPENAI_API_KEY.")

conn = connect()
init_db(conn)

_stop = {
  "the", "and", "for", "are", "with", "this", "that", "from", "into", "your", "you",
  "what", "when", "where", "which", "who", "whom", "why", "how", "does", "did", "can",
  "to", "of", "in", "on", "a", "an", "is", "it", "as", "at", "by", "or", "be",
}


def highlight(text: str, query: str) -> str:
  safe = html.escape(text or "")
  tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9]{3,}", query or "")]
  terms = []
  for t in tokens:
    if t in _stop:
      continue
    if t not in terms:
      terms.append(t)
    if len(terms) >= 8:
      break

  for term in terms:
    safe = re.sub(rf"(?i)\\b({re.escape(term)})\\b", r"<mark>\\1</mark>", safe)
  return safe


with st.sidebar:
  st.header("Corpus")
  uploads = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
  if uploads:
    ingested = 0
    for data, name in iter_supported_uploads(uploads):
      doc = ingest_pdf(data, name)
      upsert_document(conn, doc.doc_id, doc.name, doc.sha256)
      replace_chunks(conn, doc.doc_id, doc.chunks)
      ingested += 1
    st.success(f"Ingested {ingested} document(s)")

  st.divider()
  docs = list_documents(conn)
  st.subheader("Documents")
  if not docs:
    st.write("No documents yet.")
  else:
    for d in docs[:30]:
      st.write(f"- {d['name']}")

  st.divider()
  st.subheader("Settings")
  top_k = st.slider("Top K passages", min_value=2, max_value=10, value=5)
  min_score = st.slider("Min relevance (TF-IDF score)", min_value=0.0, max_value=0.5, value=0.12, step=0.01)
  show_highlights = st.checkbox("Highlight query terms", value=True)
  model = st.text_input("OpenAI model (optional)", value=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))

chunks = list(iter_chunks(conn))

col1, col2 = st.columns([1.2, 1])

with col1:
  st.subheader("Ask")
  question = st.text_area("Question", placeholder="Ask something about the uploaded PDFs...", height=110)
  ask = st.button("Answer", type="primary", disabled=not question.strip() or not chunks)

with col2:
  st.subheader("Index")
  st.metric("Chunks", len(chunks))
  st.write("Index builds automatically when you ask a question.")

if not chunks:
  st.info("Upload at least one PDF to start.")
  st.stop()

if ask:
  with st.spinner("Retrieving passages..."):
    vectorizer, matrix = build_or_load_index(chunks)
    results = cosine_top_k(vectorizer, matrix, chunks, question, k=top_k)

  st.subheader("Answer")
  if not results or results[0].score < float(min_score):
    st.warning("No sufficiently relevant passages were found for that question. Try rephrasing, adding keywords, or uploading more documents.")
    results = results[:top_k]
    if results:
      st.subheader("Top Matches")
      for r in results:
        cite = f"{r.chunk.doc_name}#p{r.chunk.page}"
        snippet = r.chunk.text
        st.caption(f"{cite} (score {r.score:.3f})")
        if show_highlights:
          st.markdown(highlight(snippet, question), unsafe_allow_html=True)
        else:
          st.write(snippet)
        st.write("---")
    st.stop()

  ans = answer_question(question, results, model=model)
  if ans.warnings:
    st.warning(" ".join(ans.warnings))
  st.write(ans.answer)

  st.subheader("Sources")
  # Click-to-preview sources.
  if "selected_source" not in st.session_state:
    st.session_state["selected_source"] = None

  sources = []
  for r in results:
    sources.append({
      "cite": f"{r.chunk.doc_name}#p{r.chunk.page}",
      "score": r.score,
      "text": r.chunk.text,
    })

  cites = []
  for s in sources:
    if s["cite"] not in cites:
      cites.append(s["cite"])

  cols = st.columns(min(4, max(1, len(cites))))
  for i, c in enumerate(cites):
    if cols[i % len(cols)].button(c, key=f"cite-btn-{i}"):
      st.session_state["selected_source"] = c

  selected = st.session_state.get("selected_source") or (cites[0] if cites else None)
  if selected:
    st.caption(f"Preview: {selected}")
    for s in sources:
      if s["cite"] != selected:
        continue
      if show_highlights:
        st.markdown(highlight(s["text"], question), unsafe_allow_html=True)
      else:
        st.write(s["text"])
      st.caption(f"score {s['score']:.3f}")

  with st.expander("Show retrieved context"):
    for r in results:
      cite = f"[{r.chunk.doc_name}#p{r.chunk.page}]"
      st.caption(f"{cite} score {r.score:.3f}")
      if show_highlights:
        st.markdown(highlight(r.chunk.text, question), unsafe_allow_html=True)
      else:
        st.write(r.chunk.text)
      st.write("---")
