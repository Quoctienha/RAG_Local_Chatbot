from langchain_ollama import OllamaEmbeddings, OllamaLLM
from config import EMBED_MODEL, LLM_MODEL

def get_ollama_embedding(model_name=EMBED_MODEL):
    """
    Trả về OllamaEmbeddings object để dùng cho vectorstore hoặc test.
    """
    return OllamaEmbeddings(model=model_name)

def get_ollama_llm(model_name = LLM_MODEL):
    """Trả về Ollama LLM instance"""
    return OllamaLLM(model=model_name)
