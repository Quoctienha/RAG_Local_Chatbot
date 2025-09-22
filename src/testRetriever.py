from retriever import build_retriever, retrieve_docs

retriever = build_retriever()
result = retrieve_docs(retriever, "what is clean code?")
print(len(result))
print(result[3])