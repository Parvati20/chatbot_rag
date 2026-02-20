import streamlit as st
import tempfile
import os
from rag_pipeline import RAGPipeline
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="RAG Chatbot", layout="wide")
st.title("📄 Chatbot")

if "rag" not in st.session_state:
    st.session_state.rag = RAGPipeline()
    st.session_state.vector_db_ready = False
    st.session_state.chat_history = []

with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader("Choose a file", type=["pdf", "docx", "txt"])
    if uploaded_file:
        file_type = uploaded_file.type.split("/")[-1]
        if file_type == "plain":
            file_type = "txt"
        elif file_type == "msword" or file_type == "vnd.openxmlformats-officedocument.wordprocessingml.document":
            file_type = "docx"
        elif file_type == "pdf":
            file_type = "pdf"
        else:
            st.error("Unsupported file type.")
            st.stop()
        with tempfile.NamedTemporaryFile(delete=False, suffix=f'.{file_type}') as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name
        with st.spinner("Extracting and indexing document..."):
            text = st.session_state.rag.extract_text(tmp_path, file_type)
            chunks = st.session_state.rag.split_text(text)
            st.session_state.rag.build_vector_db(chunks)
            st.session_state.vector_db_ready = True
            st.success("Document indexed and ready for chat!")
        os.remove(tmp_path)

st.sidebar.markdown("---")
st.sidebar.info("Upload a document to start chatting. Your data stays local.")

st.markdown("Chat with your uploaded document. The chatbot will only answer from the document context.")

if not st.session_state.vector_db_ready:
    st.warning("Please upload a document to begin.")
    st.stop()

user_input = st.chat_input("Ask a question about your document...")

if user_input:
    with st.spinner("Retrieving relevant context and generating answer..."):
        top_chunks = st.session_state.rag.retrieve(user_input, top_k=5)
        context = "\n\n".join(top_chunks)
        answer = st.session_state.rag.nvidia_llm(user_input, context)
        st.session_state.chat_history.append((user_input, answer))

if st.session_state.chat_history:
    for q, a in st.session_state.chat_history:
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            st.markdown(a)
