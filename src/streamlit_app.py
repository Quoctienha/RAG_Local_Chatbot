# src/streamlit_app.py
import streamlit as st
from embedding import get_ollama_llm
from retriever import build_retriever
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate
from prompts import chat_prompt_template

# --- Streamlit page setup ---
st.set_page_config(page_title="RAG Chatbot", page_icon="📚")
st.title("📚 Simple RAG Chatbot")

# --- Session state ---
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )

if "history" not in st.session_state:
    st.session_state.history = []

# --- Initialize LLM, retriever and chain ---
@st.cache_resource(show_spinner=False)
def init_chain():
    llm = get_ollama_llm()  # load your Ollama LLM
    retriever = build_retriever()  # your Chroma retriever

    # Prompt for conversational retrieval
    prompt_str = chat_prompt_template()
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=prompt_str
    )

    conv_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=st.session_state.memory,
        combine_docs_chain_kwargs={"prompt": prompt},
        return_source_documents=True,
        output_key="answer",
    )

    return conv_chain

conv_chain = init_chain()

# --- User input ---
query = st.text_input("Bạn hỏi gì?")

if st.button("Gửi") and query:
    # lưu history hiển thị
    st.session_state.history.append({"role": "user", "content": query})

    # chạy RAG chain
    result = conv_chain.invoke({"question": query})
    answer = result.get("answer") or "tui không biết."
    sources = result.get("source_documents", [])

    # lưu câu trả lời vào history
    st.session_state.history.append({"role": "bot", "content": answer})

    # hiển thị trả lời
    st.markdown("**Bot trả lời:**")
    st.write(answer)

    # hiển thị snippets nguồn (nếu có)
    if sources:
        st.markdown("**Nguồn (snippets):**")
        for doc in sources[:5]:
            src = doc.metadata.get("source", "unknown")
            snippet = doc.page_content.replace("\n", " ")[:300]
            st.markdown(f"- `{src}`: {snippet}...")

# --- Hiển thị lịch sử chat ---
st.markdown("---")
st.markdown("### Lịch sử chat:")
for msg in st.session_state.history:
    if msg["role"] == "user":
        st.markdown(f"**Bạn:** {msg['content']}")
    else:
        st.markdown(f"**Bot:** {msg['content']}")

# --- Nút xóa lịch sử ---
if st.button("Xóa lịch sử"):
    st.session_state.memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )
    st.session_state.history = []
