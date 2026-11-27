import os
import uuid
import tempfile
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

st.set_page_config(page_title="Chat with your PDF", page_icon="📄")
st.title("📄 Chat with your PDF")

# ---------- Helpers ----------
@st.cache_resource
def get_embeddings():
    # Free model, runs on your laptop (downloads ~90 MB the first time)
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def build_vectorstore(files, db_choice):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = []
    for f in files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(f.read())
            path = tmp.name
        pages = PyPDFLoader(path).load()
        for p in pages:
            p.metadata["source"] = f.name
        chunks.extend(splitter.split_documents(pages))
        os.remove(path)

    embeddings = get_embeddings()
    if db_choice == "Chroma":
        return Chroma.from_documents(
            chunks, embeddings, collection_name=f"docs_{uuid.uuid4().hex}"
        )
    return FAISS.from_documents(chunks, embeddings)

def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0,
        timeout=90,
        max_retries=2,
    )

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Setup")
    db_choice = st.selectbox("Vector database", ["Chroma", "FAISS"])
    files = st.file_uploader("Upload PDF(s)", type="pdf", accept_multiple_files=True)
    if st.button("Process documents") and files:
        with st.spinner("Reading, chunking and embedding..."):
            st.session_state.db = build_vectorstore(files, db_choice)
            st.session_state.messages = []
        st.success("Done! Ask your questions.")

# ---------- Chat ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

question = st.chat_input("Ask something about your PDF...")

if question:
    if "db" not in st.session_state:
        st.warning("Please upload a PDF and click 'Process documents' first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        retriever = st.session_state.db.as_retriever(search_kwargs={"k": 4})
        docs = retriever.invoke(question)
        context = "\n\n".join(d.page_content for d in docs)

        prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the document."

Context:
{context}

Question: {question}"""

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer = get_llm().invoke(prompt).content
                except Exception as e:
                    answer = f"Error: {e}"
            st.markdown(answer)
            with st.expander("Sources"):
                for d in docs:
                    st.write(f"**{d.metadata['source']}**, page {d.metadata.get('page', 0) + 1}")
                    st.caption(d.page_content[:300] + "...")

        st.session_state.messages.append({"role": "assistant", "content": answer})