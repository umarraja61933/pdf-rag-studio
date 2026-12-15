import os
import tempfile
import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PDF RAG Studio | Groq + FAISS",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom Vibrant CSS & Smooth Animations
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        @keyframes fadeSlideUp {
            from {
                opacity: 0;
                transform: translateY(14px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        @keyframes pulseGlow {
            0%, 100% {
                box-shadow: 0 0 0 0 rgba(99, 102, 241, 0.35);
            }
            50% {
                box-shadow: 0 0 22px 4px rgba(236, 72, 153, 0.30);
            }
        }

        .stApp {
            background: radial-gradient(circle at top left, rgba(99, 102, 241, 0.10), transparent 40%),
                        radial-gradient(circle at top right, rgba(236, 72, 153, 0.10), transparent 40%),
                        radial-gradient(circle at bottom center, rgba(6, 182, 212, 0.08), transparent 45%);
        }

        .hero-banner {
            background: linear-gradient(125deg, #4f46e5 0%, #9333ea 50%, #ec4899 100%);
            padding: 1.75rem 2rem;
            border-radius: 20px;
            color: #ffffff;
            margin-bottom: 1.5rem;
            animation: fadeSlideUp 0.65s ease-out, pulseGlow 4s infinite ease-in-out;
            box-shadow: 0 12px 30px rgba(79, 70, 229, 0.22);
        }

        .hero-banner h1 {
            margin: 0 0 0.4rem 0;
            font-size: clamp(1.6rem, 3vw, 2.4rem);
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #ffffff;
        }

        .hero-banner p {
            margin: 0;
            font-size: clamp(0.95rem, 1.5vw, 1.1rem);
            opacity: 0.95;
        }

        .metric-card {
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.12), rgba(6, 182, 212, 0.12));
            border: 1px solid rgba(99, 102, 241, 0.28);
            border-radius: 16px;
            padding: 1rem 1.2rem;
            text-align: center;
            transition: transform 0.25s ease, box-shadow 0.25s ease;
            animation: fadeSlideUp 0.6s ease-out;
        }

        .metric-card:hover {
            transform: translateY(-4px);
            box-shadow: 0 10px 24px rgba(99, 102, 241, 0.18);
        }

        .metric-value {
            font-size: 1.5rem;
            font-weight: 800;
            background: linear-gradient(90deg, #6366f1, #ec4899);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .metric-label {
            font-size: 0.85rem;
            opacity: 0.85;
            margin-top: 0.2rem;
        }

        .stButton > button {
            background: linear-gradient(90deg, #6366f1 0%, #ec4899 100%) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 12px !important;
            font-weight: 600 !important;
            padding: 0.6rem 1.2rem !important;
            transition: transform 0.2s ease, box-shadow 0.2s ease !important;
        }

        .stButton > button:hover {
            transform: translateY(-2px) scale(1.01) !important;
            box-shadow: 0 8px 20px rgba(236, 72, 153, 0.35) !important;
        }

        [data-testid="stChatMessage"] {
            border-radius: 16px;
            animation: fadeSlideUp 0.35s ease-out;
        }

        @media (max-width: 768px) {
            .hero-banner {
                padding: 1.25rem;
                border-radius: 16px;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "doc_stats" not in st.session_state:
    st.session_state.doc_stats = {"pages": 0, "chunks": 0, "files": []}
if "processed_signature" not in st.session_state:
    st.session_state.processed_signature = None


# ---------------------------------------------------------------------------
# Cached Embedding Model (Open-Source HuggingFace Embeddings)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading open-source embedding model...")
def load_embeddings(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    return HuggingFaceEmbeddings(model_name=model_name)


# ---------------------------------------------------------------------------
# Helper Functions: PDF Extraction, Chunking, Embeddings & FAISS Vector DB
# ---------------------------------------------------------------------------
def extract_text_from_pdfs(uploaded_files):
    extracted_docs = []
    total_pages = 0
    file_names = []

    for file in uploaded_files:
        file_names.append(file.name)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(file.getbuffer())
            tmp_path = tmp_file.name

        try:
            reader = PdfReader(tmp_path)
            total_pages += len(reader.pages)
            for page_idx, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    extracted_docs.append(
                        {
                            "text": text,
                            "metadata": {"source": file.name, "page": page_idx},
                        }
                    )
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    return extracted_docs, total_pages, file_names


def build_faiss_index(extracted_docs, chunk_size: int, chunk_overlap: int, embeddings):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    texts = []
    metadatas = []

    for item in extracted_docs:
        chunks = splitter.split_text(item["text"])
        for chunk in chunks:
            texts.append(chunk)
            metadatas.append(item["metadata"])

    if not texts:
        return None, 0

    vectorstore = FAISS.from_texts(texts=texts, embedding=embeddings, metadatas=metadatas)
    return vectorstore, len(texts)


def resolve_groq_api_key(user_api_key: str) -> str:
    """Use user-provided key if given; otherwise fallback to preapplied secrets/env."""
    if user_api_key and user_api_key.strip():
        return user_api_key.strip()

    try:
        if "GROQ_API_KEY" in st.secrets and st.secrets["GROQ_API_KEY"]:
            return str(st.secrets["GROQ_API_KEY"]).strip()
    except Exception:
        pass

    env_key = os.environ.get("GROQ_API_KEY", "").strip()
    return env_key


def format_docs(docs):
    formatted = []
    for d in docs:
        src = d.metadata.get("source", "Document")
        pg = d.metadata.get("page", "?")
        formatted.append(f"[Source: {src} | Page {pg}]\n{d.page_content}")
    return "\n\n---\n\n".join(formatted)


# ---------------------------------------------------------------------------
# Sidebar Configuration (Model Name, API Key Fallback, Chunk Settings)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ RAG Configuration")
    st.caption("Customize your Groq open-source model, API key, and chunking settings.")

    st.markdown("### 🤖 Groq Open-Source Model")
    recommended_models = [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
        "meta-llama/llama-4-scout-17b-16e-instruct",
    ]
    selected_preset = st.selectbox(
        "Quick-select open-source model",
        options=recommended_models,
        index=0,
    )
    custom_model_name = st.text_input(
        "Model Name (editable / custom)",
        value=selected_preset,
        help="Enter any active Groq open-source model ID (e.g., openai/gpt-oss-120b or openai/gpt-oss-20b).",
    ).strip()
    active_model = custom_model_name if custom_model_name else selected_preset

    st.markdown("### 🔑 Groq API Key")
    preapplied_available = False
    try:
        preapplied_available = bool(st.secrets.get("GROQ_API_KEY")) or bool(
            os.environ.get("GROQ_API_KEY")
        )
    except Exception:
        preapplied_available = bool(os.environ.get("GROQ_API_KEY"))

    if preapplied_available:
        st.success("Preapplied Groq API key detected. Enter your own below if needed.")
    else:
        st.info("No preapplied key found. Please enter your Groq API key below.")

    user_groq_key = st.text_input(
        "Custom Groq API Key (overrides preapplied key)",
        type="password",
        placeholder="gsk_...",
        help="Leave blank to use the preapplied API key; paste your own key if the default key fails or hits limits.",
    )

    with st.expander("✂️ Chunking & Retrieval Settings", expanded=False):
        chunk_size = st.slider("Chunk Size (characters)", 300, 2500, 1000, step=100)
        chunk_overlap = st.slider("Chunk Overlap (characters)", 0, 500, 150, step=25)
        top_k = st.slider("Retrieved Chunks (Top-K)", 2, 10, 4)

    if st.button("🗑️ Clear Chat & Reset Index", use_container_width=True):
        st.session_state.messages = []
        st.session_state.vectorstore = None
        st.session_state.doc_stats = {"pages": 0, "chunks": 0, "files": []}
        st.session_state.processed_signature = None
        st.rerun()

# ---------------------------------------------------------------------------
# Main Header & Overview
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1>⚡ PDF RAG Studio</h1>
        <p>Upload PDFs • Extract & Chunk Text • Embed with HuggingFace • Store in FAISS • Chat via Groq Open-Source LLMs</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# PDF Upload & Indexing Section
# ---------------------------------------------------------------------------
st.markdown("### 📄 1. Upload & Index Your PDF Documents")
uploaded_files = st.file_uploader(
    "Choose one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True,
    help="Upload PDFs to extract text, split into chunks, generate embeddings, and index in FAISS.",
)

if uploaded_files:
    current_signature = tuple(
        (f.name, f.size, chunk_size, chunk_overlap) for f in uploaded_files
    )

    process_clicked = st.button("🚀 Process PDFs & Build FAISS Vector DB", use_container_width=False)

    if process_clicked or st.session_state.processed_signature != current_signature:
        with st.spinner("Extracting text, creating chunks, computing embeddings, and building FAISS index..."):
            extracted_docs, total_pages, file_names = extract_text_from_pdfs(uploaded_files)
            if not extracted_docs:
                st.error("No extractable text was found in the uploaded PDF(s). Try text-based PDFs.")
            else:
                embeddings = load_embeddings()
                vectorstore, num_chunks = build_faiss_index(
                    extracted_docs=extracted_docs,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    embeddings=embeddings,
                )
                if vectorstore is not None:
                    st.session_state.vectorstore = vectorstore
                    st.session_state.doc_stats = {
                        "pages": total_pages,
                        "chunks": num_chunks,
                        "files": file_names,
                    }
                    st.session_state.processed_signature = current_signature
                    st.success(
                        f"Indexed **{len(file_names)}** PDF(s) into **{num_chunks}** FAISS vector chunks!"
                    )

# Stats Row
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">{st.session_state.doc_stats["pages"]}</div>
            <div class="metric-label">Total Pages Extracted</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">{st.session_state.doc_stats["chunks"]}</div>
            <div class="metric-label">FAISS Vector Chunks</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col3:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">{active_model.split("/")[-1][:18]}</div>
            <div class="metric-label">Active Groq Model</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()

# ---------------------------------------------------------------------------
# Chat Interface Section
# ---------------------------------------------------------------------------
st.markdown("### 💬 2. Ask Questions About Your PDFs")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 View Retrieved Context Chunks"):
                for idx, src_text in enumerate(msg["sources"], start=1):
                    st.markdown(f"**Chunk {idx}:**\n\n{src_text}")

prompt = st.chat_input("Ask anything from your uploaded PDFs...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    api_key_to_use = resolve_groq_api_key(user_groq_key)

    if not api_key_to_use:
        err_msg = "⚠️ Please provide a **Groq API Key** in the sidebar (or configure `GROQ_API_KEY` in Streamlit Secrets)."
        with st.chat_message("assistant"):
            st.error(err_msg)
        st.session_state.messages.append({"role": "assistant", "content": err_msg})
    elif st.session_state.vectorstore is None:
        warn_msg = "📄 Please upload at least one **PDF document** above so I can build the FAISS index and answer your question."
        with st.chat_message("assistant"):
            st.warning(warn_msg)
        st.session_state.messages.append({"role": "assistant", "content": warn_msg})
    else:
        with st.chat_message("assistant"):
            with st.spinner(f"Retrieving context & generating response with `{active_model}`..."):
                try:
                    retriever = st.session_state.vectorstore.as_retriever(
                        search_kwargs={"k": top_k}
                    )
                    retrieved_docs = retriever.invoke(prompt)

                    llm = ChatGroq(
                        api_key=api_key_to_use,
                        model=active_model,
                        temperature=0.2,
                    )

                    rag_prompt = ChatPromptTemplate.from_template(
                        """You are a helpful, accurate AI assistant answering questions using ONLY the provided PDF context.
If the answer cannot be found in the context, clearly state that the document does not contain that information.
Cite the source file and page number when helpful.

Context:
{context}

Question:
{question}

Answer:"""
                    )

                    chain = (
                        {
                            "context": lambda _: format_docs(retrieved_docs),
                            "question": RunnablePassthrough(),
                        }
                        | rag_prompt
                        | llm
                        | StrOutputParser()
                    )

                    answer = chain.invoke(prompt)
                    source_snippets = [
                        f"*`{d.metadata.get('source', 'PDF')}` — Page {d.metadata.get('page', '?')}*\n\n{d.page_content}"
                        for d in retrieved_docs
                    ]

                    st.markdown(answer)
                    if source_snippets:
                        with st.expander("📚 View Retrieved Context Chunks"):
                            for idx, src_text in enumerate(source_snippets, start=1):
                                st.markdown(f"**Chunk {idx}:**\n\n{src_text}")

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": source_snippets,
                        }
                    )
                except Exception as exc:
                    fail_msg = (
                        f"❌ **Error calling Groq (`{active_model}`):** {exc}\n\n"
                        "Tip: Check that your API key is valid and that the model ID in the sidebar is currently supported by Groq."
                    )
                    st.error(fail_msg)
                    st.session_state.messages.append({"role": "assistant", "content": fail_msg})