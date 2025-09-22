from loader import load_pdfs
from splitter import split_docs
from vectorStore import create_chroma_vectorstore
from config import PDFS_DIR, PERSIST_DIR, EMBED_MODEL


docs = load_pdfs(PDFS_DIR)
chunks = split_docs(docs)
#print(chunks[0].page_content)
vectordb = create_chroma_vectorstore(chunks, persist_dir=PERSIST_DIR, model_name=EMBED_MODEL)
