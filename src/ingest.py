import os
import glob
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DATA_PATH = "data/"
DB_FAISS_PATH = "vectorstore/db_faiss"

def load_pdfs(data_dir):
    docs = []
    for pdf_path in glob.glob(os.path.join(data_dir, "*.pdf")):
        reader = PdfReader(pdf_path)
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(Document(
                    page_content=text,
                    metadata={"source": os.path.basename(pdf_path), "page": page_num + 1}
                ))
    return docs

def build_vector_db():
    if not os.path.exists(DATA_PATH) or not glob.glob(os.path.join(DATA_PATH, "*.pdf")):
        print(f"No PDFs found in '{DATA_PATH}'. Add some PDF files first!")
        return

    print("1. Loading PDFs...")
    documents = load_pdfs(DATA_PATH)
    print(f"Loaded {len(documents)} pages.")

    print("2. Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} text chunks.")

    print("3. Downloading multilingual embedding model & creating vectors...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    db = FAISS.from_documents(chunks, embeddings)
    os.makedirs("vectorstore", exist_ok=True)
    db.save_local(DB_FAISS_PATH)
    print(f"Success! Vector database saved to '{DB_FAISS_PATH}'.")

if __name__ == "__main__":
    build_vector_db()
