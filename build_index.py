# build_index.py
"""Build the FAISS index from PDFs in data/. Run once before the app."""
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from src.rag import _embeddings, DB_FAISS_PATH


def main():
    docs = []
    for fname in sorted(os.listdir("data")):
        if fname.lower().endswith(".pdf"):
            docs.extend(PyPDFLoader(os.path.join("data", fname)).load())
    if not docs:
        raise SystemExit("No PDFs found in data/")
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=120
    ).split_documents(docs)
    FAISS.from_documents(chunks, _embeddings()).save_local(DB_FAISS_PATH)
    print(f"Indexed {len(chunks)} chunks from {len(docs)} pages into {DB_FAISS_PATH}")


if __name__ == "__main__":
    main()