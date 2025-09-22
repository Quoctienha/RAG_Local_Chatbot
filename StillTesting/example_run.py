# src/example_run.py
from embedding import get_ollama_llm
from retriever import build_retriever, retrieve_docs
from conv_chain import build_conversational_chain
from faithful_chain import chat_faithful, recommend_books
from config import LLM_MODEL, PERSIST_DIR, EMBED_MODEL

def main():

    llm = get_ollama_llm(LLM_MODEL)
    retriever = build_retriever(persist_dir=PERSIST_DIR, model_name=EMBED_MODEL)

    # build conv chain + memory
    conv_chain= build_conversational_chain()

    # choose mode and query
    while True:
        mode = input("Mode (chat/recommend): ").strip().lower()
        q = input("Query: ").strip()
        if mode.startswith("q"):
             break
        elif mode.startswith("r"):
            # Recommend: will only recommend among docs retrieved
            res = recommend_books(q, retriever, llm, top_docs_k=60)
            print("=== Recommend text ===")
            print(res["text"])
            print("Candidates:", [c["book_id"] for c in res.get("candidates", [])])
        else:
            # Chat faithful: if no docs => "tui không biết."
            out = chat_faithful(q, retriever, conv_chain)
            print("=== Chat answer ===")
            print(out["answer"])
            print("Sources:", [d.metadata.get("source") for d in out["source_documents"][:6]])

if __name__ == "__main__":
    main()
