from embedding import get_ollama_llm
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from retriever import build_retriever


def build_conversational_chain():
    llm = get_ollama_llm()
    retriever = build_retriever()

    memory = ConversationBufferMemory(
        memory_key='chat_history', 
        return_messages=True,
        output_key="answer"
    )

    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory
    )
    return conversation_chain
