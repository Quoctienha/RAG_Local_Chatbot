import os
from langchain_community.document_loaders import PyPDFLoader

def load_pdfs(pdf_dir: str):
    """
    Load tất cả file PDF trong folder pdf_dir.
    Trả về list Document.
    """
    all_docs = []
    for fname in os.listdir(pdf_dir):
        if fname.endswith(".pdf"):
            path = os.path.join(pdf_dir, fname)
            loader = PyPDFLoader(path)
            try:
                docs = loader.load()
                for d in docs:
                    d.metadata["source"] = fname
                all_docs.extend(docs)
                print(f"Loaded {fname}, {len(docs)} pages")
            except Exception as e:
                print(f"[ERROR] Không load được {fname}: {e}")
    return all_docs