import os
import re
import logging
from pathlib import Path
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# Explicitly load .env from the project root directory
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DB_FAISS_PATH = "vectorstore/db_faiss"
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Two models: a reasoning model is fine for the final answer, but a plain
# non-reasoning chat model is required for strict-format query expansion.
ANSWER_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
EXPANSION_MODEL = os.getenv("GROQ_EXPANSION_MODEL", "llama-3.1-8b-instant")

# Retrieval config
K_PER_QUERY = 4      # chunks fetched per query string
FINAL_K = 6          # chunks kept after merge + dedup

PERSIAN_RE = re.compile(r"[\u0600-\u06FF]")


def detect_language(text: str) -> str:
    """Return 'fa' if text contains Persian/Arabic script, else 'en'."""
    return "fa" if PERSIAN_RE.search(text) else "en"


SYSTEM_PROMPT = """You are a precise bilingual (English and Persian) research assistant.
Answer the user's question using ONLY the provided context snippets below.
- Reply in the SAME language as the user's question (English or Persian), even if the source document is in the other language.
- You MAY synthesize, summarize, or infer a definition from the context — you do not need a literal sentence match.
- Cite every factual claim inline like [Source: filename.pdf, Page X].
- If the context truly lacks the answer, say "I cannot find this information in the provided documents." Do not guess.

Context:
{context}
"""

EXPANSION_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You translate a search query between English and Persian for a bilingual "
     "document retrieval system.\n"
     "Output EXACTLY two lines. No preamble, no explanations, no markdown, no "
     "quotes, no code fences.\n"
     "Line 1 must start with 'EN:' followed by an English search phrase.\n"
     "Line 2 must start with 'FA:' followed by a Persian search phrase.\n"
     "If the input is already in English, still produce a Persian translation. "
     "If the input is already in Persian, still produce an English translation.\n"
     "Do NOT answer the question. Do NOT repeat the input verbatim."),
    ("human", "{query}"),
])

_EN_PREFIX = re.compile(r"^\s*(?:EN|ENGLISH)\s*[:\-]\s*(.+)$", re.IGNORECASE)
_FA_PREFIX = re.compile(r"^\s*(?:FA|FARSI|PERSIAN)\s*[:\-]\s*(.+)$", re.IGNORECASE)


def _answer_llm():
    return ChatGroq(model=ANSWER_MODEL, temperature=0.1)


def _expansion_llm():
    return ChatGroq(model=EXPANSION_MODEL, temperature=0.0)


def _embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def get_rag_chain():
    """
    Load FAISS + build prompt + LLM. Returns (db, prompt, llm).
    Kept for backward compatibility with your existing code.
    """
    db = FAISS.load_local(
        DB_FAISS_PATH,
        _embeddings(),
        allow_dangerous_deserialization=True,
    )
    llm = _answer_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])
    return db, prompt, llm


# ---------------------------------------------------------------------------
# Bilingual query expansion
# ---------------------------------------------------------------------------
def expand_query_debug(query: str):
    """
    Returns (en_query, fa_query, raw_output).

    Never raises. If parsing fails, both queries fall back to the original
    query (so retrieval still runs) and the raw LLM output is returned so you
    can see WHY it failed.

    If the model emits multiple EN:/FA: blocks (e.g. a reasoning trace followed
    by the final answer), we keep the LAST match of each.
    """
    raw = ""
    try:
        resp = (EXPANSION_PROMPT | _expansion_llm()).invoke({"query": query})
        raw = resp.content if hasattr(resp, "content") else str(resp)
    except Exception as e:
        logger.warning("Expansion call raised: %s", e)
        raw = f"<error: {e}>"

    en = fa = None
    for line in raw.splitlines():
        m = _EN_PREFIX.match(line)
        if m:
            en = m.group(1).strip().strip('"\'')
            continue
        m = _FA_PREFIX.match(line)
        if m:
            fa = m.group(1).strip().strip('"\'')
            continue

    if en is None or fa is None:
        logger.warning(
            "Expansion parse failed (en=%r, fa=%r). Raw output:\n%s",
            en, fa, raw,
        )
        return query, query, raw

    return en, fa, raw


def expand_query(query: str):
    """Backward-compatible wrapper: returns (en_query, fa_query)."""
    en, fa, _ = expand_query_debug(query)
    return en, fa


# ---------------------------------------------------------------------------
# Multi-query retrieval + dedup
# ---------------------------------------------------------------------------
def _doc_key(doc):
    src = doc.metadata.get("source", "")
    page = doc.metadata.get("page", "")
    return f"{src}::{page}::{doc.page_content[:80]}"


def _retrieve_from_queries(db, queries, k):
    """Run similarity_search for each query, merge + dedup, keep top k."""
    merged = {}
    for q in queries:
        if not q:
            continue
        try:
            hits = db.similarity_search(q, k=K_PER_QUERY)
        except Exception as e:
            logger.warning("similarity_search failed for %r: %s", q, e)
            continue
        for d in hits:
            merged.setdefault(_doc_key(d), d)
    return list(merged.values())[:k]


def retrieve_bilingual(db, query: str, k: int = FINAL_K, llm=None):
    """
    Search FAISS with original + expanded EN + expanded FA queries,
    merge + dedup, keep top k. Returns (docs, expanded_dict).
    """
    en_q, fa_q, _ = expand_query_debug(query)
    queries = [q for q in {query, en_q, fa_q} if q]
    docs = _retrieve_from_queries(db, queries, k)
    return docs, {"en": en_q, "fa": fa_q}


# ---------------------------------------------------------------------------
# Answering
# ---------------------------------------------------------------------------
def _format_context(docs):
    parts = []
    for d in docs:
        src = os.path.basename(d.metadata.get("source", "unknown.pdf"))
        page = d.metadata.get("page", "?")
        parts.append(
            f"[Source: {src}, Page {page}]\n{d.page_content}"
        )
    return "\n\n---\n\n".join(parts)


def ask_question(question: str, k: int = FINAL_K):
    """
    Full pipeline. Returns (answer_text, docs_used).
    Mirrors your original signature so existing callers keep working.
    """
    db, prompt, llm = get_rag_chain()
    docs, expanded = retrieve_bilingual(db, question, k=k, llm=llm)

    if not docs:
        return (
            "I cannot find this information in the provided documents.",
            [],
        )

    messages = prompt.format_messages(
        context=_format_context(docs),
        question=question,
    )
    response = llm.invoke(messages)
    return response.content, docs


def ask_question_debug(question: str, k: int = FINAL_K):
    """
    Same as ask_question but also returns the expansion, raw LLM output,
    and source list. Used by the Streamlit debug expander.
    """
    db, prompt, llm = get_rag_chain()

    en_q, fa_q, raw = expand_query_debug(question)
    queries = [q for q in {question, en_q, fa_q} if q]
    docs = _retrieve_from_queries(db, queries, k)

    expanded = {"en": en_q, "fa": fa_q}

    if not docs:
        return {
            "answer": "I cannot find this information in the provided documents.",
            "sources": [],
            "expanded": expanded,
            "raw": raw,
        }

    messages = prompt.format_messages(
        context=_format_context(docs),
        question=question,
    )
    response = llm.invoke(messages)

    sources = [
        {
            "file": os.path.basename(d.metadata.get("source", "unknown.pdf")),
            "page": d.metadata.get("page", "?"),
        }
        for d in docs
    ]
    return {
        "answer": response.content,
        "sources": sources,
        "expanded": expanded,
        "raw": raw,
    }


if __name__ == "__main__":
    q = input("Ask a question (English or Persian): ")
    answer, sources = ask_question(q)
    print("\n--- Answer ---\n", answer)
    print("\n--- Sources ---")
    for d in sources:
        print(f"- {os.path.basename(d.metadata.get('source', '?'))} "
              f"(Page {d.metadata.get('page', '?')})")