# src/streamlit_app.py
import streamlit as st
from embedding import get_ollama_llm
from retriever import build_retriever, retrieve_docs
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate
from prompts import chat_prompt_template

# --- Streamlit page setup ---
st.set_page_config(page_title="RAG Chatbot", page_icon="📚")
st.title("📚 Simple RAG Chatbot")

if "history" not in st.session_state:
    st.session_state.history = []

#load prompt
prompt_str = chat_prompt_template()


llm = get_ollama_llm()  # load your Ollama LLM
#retriever = build_retriever()  # your Chroma retriever

def generate(query_text, docs):
    
    context_text = "\n\n---\n\n".join([doc.page_content for doc in docs])
    prompt_template = PromptTemplate.from_template(template=prompt_str)
    prompt = prompt_template.format(context=context_text, question=query_text)
    print(prompt)
    result = llm.invoke(prompt)
    return result

# --- User input ---
query = st.text_input("Bạn hỏi gì?")

if st.button("Gửi") and query:
    # lưu history hiển thị
    st.session_state.history.append({"role": "user", "content": query})

    # Search the DB.
    docs = []
    docs = retrieve_docs(query)
    
    #generate
    result = generate(query, docs)
    #answer = result.get("answer")
    #sources = result.get("source_documents", [])

    # lưu câu trả lời vào history
    st.session_state.history.append({"role": "bot", "content": result})

    # hiển thị trả lời
    st.markdown("**Bot trả lời:**")
    st.write(result)

    # hiển thị snippets nguồn (nếu có)
    if docs:
        st.markdown("**Nguồn (snippets):**")
        for doc in docs[:5]:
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
    st.session_state.history = []