from embedding import get_ollama_embedding
from config import EMBED_MODEL

embedding_fn = get_ollama_embedding(EMBED_MODEL)
input_text1 = "dog"
input_text2 = "puppy"
vector1 = embedding_fn.embed_query(input_text1)
vector2 = embedding_fn.embed_query(input_text2)
#print(vector1[:700])
print(len(vector1))
print("========================================================================================================================")
#print(vector2[:700])
print(len(vector2))