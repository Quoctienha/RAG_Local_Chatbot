from langchain.text_splitter import RecursiveCharacterTextSplitter

def split_docs(docs, chunk_size=1000, chunk_overlap=200):
    """
    Split documents thành chunks nhỏ để dùng cho RAG.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)
    print(f"Split {len(docs)} docs -> {len(chunks)} chunks")
    return chunks

