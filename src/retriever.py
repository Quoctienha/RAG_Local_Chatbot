from vectorStore import load_chroma_vectorstore
from config import PERSIST_DIR, EMBED_MODEL

def build_retriever(persist_dir=PERSIST_DIR, model_name=EMBED_MODEL):

    vectordb = load_chroma_vectorstore(persist_dir=persist_dir, model_name=model_name)
    retriever = vectordb.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"score_threshold": 0.5}
    )
    return retriever

def retrieve_docs(query):
    retriever = build_retriever() 
    docs = retriever.invoke(query)
    return docs
