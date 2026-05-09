import os
import shutil
import streamlit as st
from dotenv import load_dotenv
from ingest import ingest_docs
from langchain_groq import ChatGroq
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

st.set_page_config(page_title="DocChat AI", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=Inter:wght@300;400;500&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; background-color: #0f0f0f; color: #f0f0f0; }
    .stApp { background-color: #0f0f0f; }
    .main-title { font-family: 'Syne', sans-serif; font-size: 2.8rem; font-weight: 800; background: linear-gradient(135deg, #ffffff 0%, #a78bfa 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0; }
    .subtitle { color: #666; font-size: 0.95rem; margin-top: 0.2rem; margin-bottom: 2rem; }
    .user-bubble { background: #1e1e2e; border: 1px solid #2a2a3e; border-radius: 16px 16px 4px 16px; padding: 12px 18px; margin: 8px 0; max-width: 80%; margin-left: auto; color: #e2e2f0; }
    .bot-bubble { background: #13131f; border: 1px solid #a78bfa33; border-radius: 16px 16px 16px 4px; padding: 12px 18px; margin: 8px 0; max-width: 85%; color: #e2e2f0; }
    .source-tag { display: inline-block; background: #1e1e2e; border: 1px solid #a78bfa55; color: #a78bfa; font-size: 0.75rem; padding: 2px 10px; border-radius: 20px; margin: 4px 3px 0 0; }
    [data-testid="stSidebar"] { background-color: #0a0a0f !important; border-right: 1px solid #1e1e2e; }
    .stButton > button { background: linear-gradient(135deg, #7c3aed, #a78bfa); color: white; border: none; border-radius: 8px; font-family: 'Syne', sans-serif; font-weight: 700; padding: 0.5rem 1.2rem; width: 100%; }
    .status-badge { display: inline-block; padding: 4px 12px; border-radius: 20px; font-size: 0.78rem; font-weight: 500; }
    .badge-ready { background: #052e16; color: #4ade80; border: 1px solid #166534; }
    .badge-waiting { background: #1c1917; color: #a8a29e; border: 1px solid #292524; }
</style>
""", unsafe_allow_html=True)

# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chain" not in st.session_state:
    st.session_state.chain = None


def build_chain(vectorstore):
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.2,
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant that answers questions based on the provided documents.
Use the following context to answer the question. If you don't know the answer from the context, say so.

Context:
{context}"""),
        ("human", "{input}"),
    ])

    doc_chain = create_stuff_documents_chain(llm, prompt)
    chain = create_retrieval_chain(
        vectorstore.as_retriever(search_kwargs={"k": 4}),
        doc_chain
    )
    return chain


# Sidebar
with st.sidebar:
    st.markdown("<h2 style='font-family:Syne;font-weight:800;'>DocChat AI</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#666;font-size:0.85rem;'>Upload documents, ask anything.</p>", unsafe_allow_html=True)
    st.divider()

    uploaded_files = st.file_uploader(
        "Upload PDFs or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

    if uploaded_files:
        if st.button("Index Documents"):
            save_dir = "./docs"

            # ── Clear old docs and vectorstore completely ──
            if os.path.exists(save_dir):
                shutil.rmtree(save_dir)
            os.makedirs(save_dir, exist_ok=True)

            if os.path.exists("./chroma_db"):
                shutil.rmtree("./chroma_db")

            with st.spinner("Indexing your documents..."):
                for f in uploaded_files:
                    with open(os.path.join(save_dir, f.name), "wb") as out:
                        out.write(f.read())

                vs = ingest_docs(save_dir)
                if vs:
                    st.session_state.vectorstore = vs
                    st.session_state.chain = build_chain(vs)
                    st.session_state.messages = []
                    st.success(f"{len(uploaded_files)} file(s) indexed!")

    st.divider()

    if st.session_state.vectorstore:
        st.markdown("<span class='status-badge badge-ready'>Ready to chat</span>", unsafe_allow_html=True)
    else:
        st.markdown("<span class='status-badge badge-waiting'>No documents loaded</span>", unsafe_allow_html=True)

    st.divider()

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    if st.button("Clear Documents"):
        if os.path.exists("./chroma_db"):
            shutil.rmtree("./chroma_db")
        if os.path.exists("./docs"):
            shutil.rmtree("./docs")
        st.session_state.vectorstore = None
        st.session_state.chain = None
        st.session_state.messages = []
        st.success("Documents cleared!")
        st.rerun()


# Main area
st.markdown("<p class='main-title'>DocChat AI</p>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Ask questions about your uploaded documents</p>", unsafe_allow_html=True)

# Display chat history
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"<div class='user-bubble'>You: {msg['content']}</div>", unsafe_allow_html=True)
    else:
        answer = msg["content"]
        sources = msg.get("sources", [])
        source_tags = "".join([f"<span class='source-tag'>{s}</span>" for s in sources])
        st.markdown(
            f"<div class='bot-bubble'>AI: {answer}"
            + (f"<br><br>{source_tags}" if source_tags else "")
            + "</div>",
            unsafe_allow_html=True
        )

# Chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    if not st.session_state.chain:
        st.warning("Please upload and index documents first using the sidebar.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.markdown(f"<div class='user-bubble'>You: {prompt}</div>", unsafe_allow_html=True)

        with st.spinner("Thinking..."):
            result = st.session_state.chain.invoke({"input": prompt})
            answer = result["answer"]
            source_docs = result.get("context", [])

            seen = set()
            sources = []
            for doc in source_docs:
                src = os.path.basename(doc.metadata.get("source", "unknown"))
                page = doc.metadata.get("page", "")
                label = src + (f" p.{page+1}" if page != "" else "")
                if label not in seen:
                    sources.append(label)
                    seen.add(label)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources
        })
        st.rerun()