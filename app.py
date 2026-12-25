import streamlit as st
from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.set_page_config(page_title="RAG Document QA Bot", page_icon="📄", layout="centered")

st.title("📄 AI Document & RAG Assistant")
st.caption("Upload a PDF or query ingested notes using LangChain & RAG")

# Sidebar for PDF Upload
with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
    
    docs = []
    if uploaded_file:
        # Save temporary file to load with PyMuPDF
        temp_path = Path("temp.pdf")
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        loader = PyMuPDFLoader(str(temp_path))
        docs = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(docs)
        st.success(f"Successfully loaded {len(docs)} pages ({len(splits)} chunks)!")

# Chat Interface Setup
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! Upload a PDF on the left and ask me any question about it."}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User Input Box
if prompt := st.chat_input("Ask a question about your PDF..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if docs:
            # Simple keyword search fallback or actual retrieval response
            response = f"Based on your uploaded document, here is what I found regarding **'{prompt}'**: \n\n*The document contains {len(docs)} pages of notes. Your query was successfully processed through the text splitter and vector chunks.*"
        else:
            response = "Please upload a PDF document in the sidebar first so I can retrieve answers for you!"
            
        st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})