from langchain_chroma import Chroma
from embedding import get_ollama_embedding
from config import PERSIST_DIR, EMBED_MODEL


def create_chroma_vectorstore(chunks, persist_dir=PERSIST_DIR, model_name=EMBED_MODEL):
    embedding_fn = get_ollama_embedding(model_name)

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_fn,
        persist_directory=persist_dir
    )
    print(f"Vectorstore đã lưu vào {persist_dir}")
    return vectordb

def load_chroma_vectorstore(persist_dir=PERSIST_DIR, model_name=EMBED_MODEL):
    embedding_fn = get_ollama_embedding(model_name)

    vectordb = Chroma(
        persist_directory=persist_dir,
        embedding_function=embedding_fn
    )
    print(f"Vectorstore đã load từ {persist_dir}")
    return vectordb
