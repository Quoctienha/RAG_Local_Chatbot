from loader import load_pdfs
from splitter import split_docs
from embedding import get_ollama_embedding
from langchain_chroma import Chroma
from config import PERSIST_DIR, EMBED_MODEL

def add_pdf_to_chroma(pdf_path, persist_dir=PERSIST_DIR, model_name=EMBED_MODEL):
    # 1. Load PDF mới
    docs = load_pdfs(pdf_path)

    # 2. Tách thành chunks
    chunks = split_docs(docs)

    # 3. Load lại vectorstore cũ
    embedding_fn = get_ollama_embedding(model_name)
    vectordb = Chroma(
        persist_directory=persist_dir,
        embedding_function=embedding_fn
    )

    # 4. Thêm chunks mới vào DB
    vectordb.add_documents(chunks)

    print(f"Đã thêm {len(chunks)} chunks từ {pdf_path} vào {persist_dir}")
    return vectordb
