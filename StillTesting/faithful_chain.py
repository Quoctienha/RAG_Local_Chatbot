from typing import Dict, Any, List
from collections import defaultdict
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

from prompts import recommend_prompt_template
from retriever import retrieve_docs 

def recommend_books(query: str, retriever, llm, top_docs_k: int = 60) -> Dict[str, Any]:
    """
    RAG Recommend (faithful):
     - retrieve top_docs_k
     - group documents by metadata['source'] (book/pdf)
     - only recommend among those sources
     - if none found -> return honest message
     - else: use LLM to generate 1-2 sentence reasons for each recommended book based solely on snippets
    Returns:
      {"text": ..., "candidates": [{"book_id":..., "snippets":[...],"score":...}, ...]}
    """
    docs = retrieve_docs(retriever, query)
    if not docs:
        return {"text": "Không tìm thấy sách phù hợp.", "candidates": []}

    # group by source
    book_map = defaultdict(list)
    for d in docs:
        src = d.metadata.get("source", "unknown")
        book_map[src].append(d.page_content or "")

    # create candidates (only those with snippet content)
    candidates = []
    for book_id, snippets in book_map.items():
        short_snips = [s.replace("\n", " ").strip() for s in snippets if s and s.strip()]
        if short_snips:
            candidates.append({"book_id": book_id, "snippets": short_snips, "score": len(short_snips)})

    if not candidates:
        return {"text": "Không tìm thấy sách phù hợp.", "candidates": []}

    # sort and cut
    candidates = sorted(candidates, key=lambda x: x["score"], reverse=True)

    # prepare context: for each book include up to 3 short snippets
    context_parts = []
    for c in candidates:
        snips = c["snippets"][:3]
        # truncate each snippet to reasonable length
        snips = [s[:600] for s in snips]
        context_parts.append(f"BOOK: {c['book_id']}\n" + "\n".join(snips))
    context_text = "\n\n---\n\n".join(context_parts)

    # prompt LLM to write reasons (faithful)
    prompt_str = recommend_prompt_template()
    prompt = PromptTemplate(input_variables=["context", "query"], template=prompt_str)
    chain =  prompt | llm

    # run LLM (we assume LLM call supports chain.run)
    reasons = chain.invoke({"context": context_text, "query": query})
    return {"text": reasons, "candidates": candidates}


def chat_faithful(query: str, retriever, conv_chain, memory) -> Dict[str, Any]:
    """
    Chat mode faithful:
     - first check retriever: if it returns no docs => return "tui không biết." and no LLM call
     - otherwise run the conv_chain (conversational retrieval chain) which will:
         - retrieve, combine docs, and call LLM with prompt that restricts to context
    Returns:
      {"answer": str, "source_documents": List[Document]}
    """
    docs = retrieve_docs(retriever, query)
    if not docs:
        return {"answer": "tui không biết.", "source_documents": []}

    out = conv_chain({"question": query})
    answer = out.get("answer") or out.get("result") or ""
    sources = out.get("source_documents", [])
    # save to memory already handled by conv_chain as we passed memory into it
    return {"answer": answer, "source_documents": sources}
