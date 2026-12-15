import os
import io
import tempfile
import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ---------------------------------------------------------------------------
# Backend Model Configuration (Hidden from UI)
# ---------------------------------------------------------------------------
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
FALLBACK_GROQ_MODEL = "llama-3.1-8b-instant"
EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PDF RAG Studio — Smart Document Assistant",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom Vibrant, Animated & Responsive CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        @keyframes fadeSlideUp {
            0% { opacity: 0; transform: translateY(16px); }
            100% { opacity: 1; transform: translateY(0); }
        }

        @keyframes gradientFlow {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }

        @keyframes shimmerBorder {
            0% { box-shadow: 0 8px 28px rgba(226, 47, 128, 0.16); }
            50% { box-shadow: 0 12px 34px rgba(129, 64, 220, 0.24); }
            100% { box-shadow: 0 8px 28px rgba(226, 47, 128, 0.16); }
        }

        @keyframes pulseBadge {
            0%, 100% { transform: scale(1); }
            50% { transform: scale(1.03); }
        }

        .stApp {
            background: radial-gradient(circle at 10% 10%, #fff4fa 0%, #f6f0ff 48%, #fffaf2 100%);
            color: #191524;
        }

        /* Hero Banner */
        .hero-card {
            background: linear-gradient(125deg, #E22F80 0%, #8140DC 52%, #FF9E20 100%);
            background-size: 220% 220%;
            animation: gradientFlow 8s ease infinite, fadeSlideUp 0.6s ease-out;
            border-radius: 22px;
            padding: 1.75rem 2.1rem;
            color: #ffffff;
            box-shadow: 0 14px 34px rgba(129, 64, 220, 0.24);
            margin-bottom: 1.4rem;
            position: relative;
            overflow: hidden;
        }

        .hero-card::after {
            content: "";
            position: absolute;
            top: -40%;
            right: -10%;
            width: 260px;
            height: 260px;
            background: radial-gradient(circle, rgba(255,255,255,0.22) 0%, transparent 70%);
            border-radius: 50%;
            pointer-events: none;
        }

        .hero-title {
            font-size: clamp(1.55rem, 3vw, 2.35rem);
            font-weight: 800;
            margin: 0 0 0.35rem 0;
            letter-spacing: -0.02em;
            color: #ffffff;
        }

        .hero-subtitle {
            font-size: clamp(0.92rem, 1.4vw, 1.06rem);
            margin: 0;
            color: rgba(255, 255, 255, 0.94);
            font-weight: 500;
        }

        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 0.9rem;
        }

        .hero-pill {
            background: rgba(255, 255, 255, 0.2);
            backdrop-filter: blur(8px);
            border: 1px solid rgba(255, 255, 255, 0.36);
            border-radius: 999px;
            padding: 0.28rem 0.85rem;
            font-size: 0.78rem;
            font-weight: 600;
            color: #ffffff;
            animation: pulseBadge 3.8s ease-in-out infinite;
        }

        /* Section Cards */
        .glass-section {
            background: rgba(255, 255, 255, 0.92);
            backdrop-filter: blur(10px);
            border: 1.5px solid #efe3fc;
            border-radius: 20px;
            padding: 1.35rem 1.5rem;
            margin-bottom: 1.2rem;
            animation: fadeSlideUp 0.55s ease-out, shimmerBorder 6s ease-in-out infinite;
        }

        /* Stat Metric Cards */
        .stat-box {
            background: #ffffff;
            border: 1.5px solid #eddff9;
            border-radius: 18px;
            padding: 1.05rem 1.2rem;
            text-align: center;
            box-shadow: 0 6px 20px rgba(129, 64, 220, 0.07);
            transition: all 0.25s cubic-bezier(0.22, 1, 0.36, 1);
            animation: fadeSlideUp 0.5s ease-out;
        }

        .stat-box:hover {
            transform: translateY(-5px) scale(1.015);
            border-color: #E22F80;
            box-shadow: 0 14px 26px rgba(226, 47, 128, 0.16);
        }

        .stat-number {
            font-size: 1.55rem;
            font-weight: 800;
            background: linear-gradient(90deg, #E22F80, #8140DC, #FF9E20);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            line-height: 1.2;
        }

        .stat-caption {
            font-size: 0.82rem;
            font-weight: 600;
            color: #5b516e;
            margin-top: 0.25rem;
        }

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #fff5fa 0%, #f3ecff 55%, #fff7eb 100%);
            border-right: 1px solid #ead7fc;
        }

        .sidebar-card {
            background: rgba(255, 255, 255, 0.88);
            border: 1px solid #e6d4fa;
            border-radius: 16px;
            padding: 0.95rem 1rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 4px 14px rgba(129, 64, 220, 0.06);
        }

        .history-pill {
            background: #ffffff;
            border-left: 4px solid #8140DC;
            border-top: 1px solid #eee2fb;
            border-right: 1px solid #eee2fb;
            border-bottom: 1px solid #eee2fb;
            border-radius: 10px;
            padding: 0.55rem 0.75rem;
            margin-bottom: 0.45rem;
            font-size: 0.82rem;
            color: #2c243b;
            transition: transform 0.2s ease, border-color 0.2s ease;
        }

        .history-pill:hover {
            transform: translateX(3px);
            border-left-color: #E22F80;
        }

        /* Primary Vibrant Buttons */
        div.stButton > button {
            background: linear-gradient(90deg, #E22F80, #8140DC, #FF9E20);
            background-size: 200% 200%;
            color: #ffffff !important;
            font-weight: 700 !important;
            border: none !important;
            border-radius: 12px !important;
            padding: 0.62rem 1.25rem !important;
            transition: all 0.25s ease !important;
            box-shadow: 0 6px 18px rgba(129, 64, 220, 0.24) !important;
        }

        div.stButton > button:hover {
            transform: translateY(-2px) scale(1.015) !important;
            background-position: 100% 50% !important;
            box-shadow: 0 10px 24px rgba(226, 47, 128, 0.34) !important;
        }

        /* Chunk Source Cards */
        .source-snippet {
            background: linear-gradient(135deg, #fff8fc 0%, #f7f2ff 100%);
            border: 1px solid #e6d4fa;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.6rem;
            font-size: 0.88rem;
            color: #282038;
        }

        /* Responsive Tweaks */
        @media (max-width: 768px) {
            .hero-card {
                padding: 1.25rem 1.2rem;
                border-radius: 16px;
            }
            .stat-box {
                margin-bottom: 0.55rem;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session State Setup
# ---------------------------------------------------------------------------
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "doc_stats" not in st.session_state:
    st.session_state.doc_stats = {"files": 0, "pages": 0, "chunks": 0, "names": []}
if "messages" not in st.session_state:
    st.session_state.messages = []
if "default_key_failed" not in st.session_state:
    st.session_state.default_key_failed = False


# ---------------------------------------------------------------------------
# Cached Open-Source Embedding Loader
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Initializing open-source embedding engine...")
def get_embedder():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_ID)


# ---------------------------------------------------------------------------
# Multi-Method PDF Text Extraction (Handles Standard + Complex PDFs)
# ---------------------------------------------------------------------------
def extract_single_pdf(uploaded_file) -> tuple[list[dict], int, bool]:
    file_bytes = uploaded_file.getvalue()
    pages_data = []
    total_pages = 0
    is_encrypted = False

    # Method 1: pypdf extraction
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:
                is_encrypted = True
                return [], len(reader.pages), True

        total_pages = len(reader.pages)
        for idx, page in enumerate(reader.pages):
            raw_text = page.extract_text() or ""
            cleaned = " ".join(raw_text.split())
            if cleaned:
                pages_data.append(
                    {"source": uploaded_file.name, "page": idx + 1, "text": cleaned}
                )
    except Exception:
        pass

    # Method 2: pdfplumber fallback if pypdf extracted zero text
    if not pages_data:
        try:
            import pdfplumber

            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                total_pages = max(total_pages, len(pdf.pages))
                for idx, page in enumerate(pdf.pages):
                    raw_text = page.extract_text() or ""
                    cleaned = " ".join(raw_text.split())
                    if cleaned:
                        pages_data.append(
                            {"source": uploaded_file.name, "page": idx + 1, "text": cleaned}
                        )
        except Exception:
            pass

    # Method 3: OCR fallback for scanned / image-only PDFs (if pytesseract + pypdfium2 exist)
    if not pages_data:
        try:
            import pypdfium2 as pdfium
            import pytesseract

            pdf_doc = pdfium.PdfDocument(file_bytes)
            total_pages = max(total_pages, len(pdf_doc))
            for idx in range(len(pdf_doc)):
                page = pdf_doc[idx]
                bitmap = page.render(scale=2.0)
                pil_image = bitmap.to_pil()
                ocr_text = pytesseract.image_to_string(pil_image) or ""
                cleaned = " ".join(ocr_text.split())
                if cleaned:
                    pages_data.append(
                        {"source": uploaded_file.name, "page": idx + 1, "text": cleaned}
                    )
        except Exception:
            pass

    return pages_data, total_pages, is_encrypted


def build_faiss_from_pdfs(uploaded_files, chunk_size: int = 900, chunk_overlap: int = 150):
    all_pages = []
    total_pages_count = 0
    encrypted_files = []
    empty_files = []

    for pdf_file in uploaded_files:
        pages_data, page_count, is_encrypted = extract_single_pdf(pdf_file)
        total_pages_count += page_count
        if is_encrypted:
            encrypted_files.append(pdf_file.name)
        elif not pages_data:
            empty_files.append(pdf_file.name)
        else:
            all_pages.extend(pages_data)

    if not all_pages:
        return None, 0, total_pages_count, encrypted_files, empty_files

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    texts = []
    metadatas = []
    for item in all_pages:
        chunks = splitter.split_text(item["text"])
        for idx, chunk in enumerate(chunks):
            texts.append(chunk)
            metadatas.append(
                {
                    "source": item["source"],
                    "page": item["page"],
                    "chunk": idx + 1,
                }
            )

    if not texts:
        return None, 0, total_pages_count, encrypted_files, empty_files

    embedder = get_embedder()
    vectorstore = FAISS.from_texts(texts=texts, embedding=embedder, metadatas=metadatas)
    return vectorstore, len(texts), total_pages_count, encrypted_files, empty_files


# ---------------------------------------------------------------------------
# Internal API Key Resolver (Never Displays Owner's Secret Key)
# ---------------------------------------------------------------------------
def get_owner_secret_key() -> str:
    try:
        if "GROQ_API_KEY" in st.secrets and st.secrets["GROQ_API_KEY"]:
            return str(st.secrets["GROQ_API_KEY"]).strip()
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY", "").strip()


def generate_rag_response(question: str, retriever, api_key: str) -> tuple[str, list]:
    retrieved_docs = retriever.invoke(question)
    context_blocks = [
        f"[{doc.metadata.get('source', 'PDF')} · Page {doc.metadata.get('page', '?')}]\n{doc.page_content}"
        for doc in retrieved_docs
    ]
    context_text = "\n\n---\n\n".join(context_blocks)

    prompt = ChatPromptTemplate.from_template(
        """You are an intelligent, helpful document assistant. Answer the user's question accurately using ONLY the provided PDF excerpts.
If the answer is not present in the document context, politely explain that the uploaded PDF does not mention it.
Mention the file name or page number when useful.

Context:
{context}

Question:
{question}

Answer:"""
    )

    for model_id in (DEFAULT_GROQ_MODEL, FALLBACK_GROQ_MODEL):
        try:
            llm = ChatGroq(api_key=api_key, model=model_id, temperature=0.2)
            chain = (
                {"context": lambda _: context_text, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
            )
            answer = chain.invoke(question)
            return answer, retrieved_docs
        except Exception as err:
            last_error = err
            if "model" not in str(err).lower() and model_id == DEFAULT_GROQ_MODEL:
                # If it's an auth/rate-limit error, don't mask it with model fallback
                raise err
    raise last_error


# ---------------------------------------------------------------------------
# Clean Sidebar (No Model Names, No Exposed Keys)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ✨ Workspace")
    st.caption("Seamless PDF Q&A experience")

    # Optional User API Key Fallback (only for shared users if default quota runs out)
    st.markdown('<div class="sidebar-card">', unsafe_allow_html=True)
    st.markdown("**🔑 API Access (Optional)**")
    st.caption(
        "Built-in service is active automatically. If the shared limit is reached, "
        "paste your own Groq API key below to continue uninterrupted."
    )
    user_custom_key = st.text_input(
        "Your Groq API Key",
        type="password",
        placeholder="gsk_...",
        label_visibility="collapsed",
        help="Optional: Enter your personal Groq API key only if the default service is unavailable.",
    ).strip()

    if st.session_state.default_key_failed and not user_custom_key:
        st.warning("Default API limit reached. Please enter your own Groq API key above to continue.")
    elif user_custom_key:
        st.success("Using your personal API key.")
    st.markdown("</div>", unsafe_allow_html=True)

    # Past Chat History Panel
    st.markdown("### 💬 Past Chat History")
    user_questions = [m["content"] for m in st.session_state.messages if m["role"] == "user"]
    if user_questions:
        for idx, q_text in enumerate(reversed(user_questions[-10:]), start=1):
            short_q = q_text if len(q_text) <= 58 else q_text[:55] + "..."
            st.markdown(f'<div class="history-pill">🗨️ {short_q}</div>', unsafe_allow_html=True)
    else:
        st.caption("Your recent questions will appear here once you start chatting.")

    st.markdown("---")
    if st.button("🗑️ Clear Chat & Reset PDF", use_container_width=True):
        st.session_state.vectorstore = None
        st.session_state.doc_stats = {"files": 0, "pages": 0, "chunks": 0, "names": []}
        st.session_state.messages = []
        st.session_state.default_key_failed = False
        st.rerun()

# Determine active API key silently
owner_key = get_owner_secret_key()
active_api_key = user_custom_key if user_custom_key else owner_key

# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">⚡ PDF RAG Studio</div>
        <div class="hero-subtitle">
            Upload your PDF documents, index them instantly into a vector knowledge base, and ask natural-language questions.
        </div>
        <div class="pill-row">
            <span class="hero-pill">📄 Smart PDF Extraction</span>
            <span class="hero-pill">🧠 Semantic Vector Search</span>
            <span class="hero-pill">⚡ Instant Answers</span>
            <span class="hero-pill">💬 Session Chat Memory</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Step 1: Upload & Index PDFs
# ---------------------------------------------------------------------------
st.markdown("#### 1. Upload & Index Your PDF Documents")
uploaded_files = st.file_uploader(
    "Choose one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True,
)

if uploaded_files:
    if st.button("🚀 Process PDFs & Build Vector Index"):
        with st.spinner("Extracting text, creating semantic chunks, and indexing..."):
            vs, chunk_count, page_count, encrypted_list, empty_list = build_faiss_from_pdfs(
                uploaded_files
            )
            if encrypted_list:
                st.error(
                    f"Password-protected PDF(s) skipped: **{', '.join(encrypted_list)}**. "
                    "Please upload an unlocked PDF."
                )
            if vs is None:
                st.error(
                    "No readable text could be extracted from the uploaded PDF(s). "
                    "If this is a scanned image PDF (e.g., mobile camera scan), please convert it using OCR or upload a selectable-text PDF."
                )
            else:
                st.session_state.vectorstore = vs
                st.session_state.doc_stats = {
                    "files": len(uploaded_files) - len(encrypted_list) - len(empty_list),
                    "pages": page_count,
                    "chunks": chunk_count,
                    "names": [f.name for f in uploaded_files],
                }
                if empty_list:
                    st.warning(
                        f"Indexed readable files, but skipped image-only PDF(s): **{', '.join(empty_list)}**."
                    )
                else:
                    st.success(
                        f"Successfully indexed **{page_count} pages** into **{chunk_count} semantic chunks**!"
                    )

# ---------------------------------------------------------------------------
# Responsive Metrics Row
# ---------------------------------------------------------------------------
stats = st.session_state.doc_stats
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(
        f"""
        <div class="stat-box">
            <div class="stat-number">{stats["files"]}</div>
            <div class="stat-caption">Indexed Documents</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f"""
        <div class="stat-box">
            <div class="stat-number">{stats["pages"]}</div>
            <div class="stat-caption">Total Pages Extracted</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f"""
        <div class="stat-box">
            <div class="stat-number">{stats["chunks"]}</div>
            <div class="stat-caption">Vector Knowledge Chunks</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")

# ---------------------------------------------------------------------------
# Step 2: Interactive Chat Interface
# ---------------------------------------------------------------------------
st.markdown("#### 2. Ask Questions About Your PDFs")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "✨"):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("🔍 View Referenced PDF Sections"):
                for src in msg["sources"]:
                    st.markdown(
                        f"""
                        <div class="source-snippet">
                            <strong>📄 {src.metadata.get('source', 'Document')} · Page {src.metadata.get('page', '?')}</strong><br>
                            {src.page_content}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

user_prompt = st.chat_input("Ask anything from your uploaded PDFs...")

if user_prompt:
    if st.session_state.vectorstore is None:
        st.warning("Please upload a PDF and click **Process PDFs & Build Vector Index** first.")
    elif not active_api_key:
        st.session_state.default_key_failed = True
        st.error(
            "API service is currently unavailable. Please enter your own Groq API key in the left sidebar to continue."
        )
    else:
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(user_prompt)

        with st.chat_message("assistant", avatar="✨"):
            try:
                with st.spinner("Searching your document & generating answer..."):
                    retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 4})
                    answer_text, source_docs = generate_rag_response(
                        user_prompt, retriever, active_api_key
                    )
                    st.session_state.default_key_failed = False
                    st.markdown(answer_text)
                    with st.expander("🔍 View Referenced PDF Sections"):
                        for src in source_docs:
                            st.markdown(
                                f"""
                                <div class="source-snippet">
                                    <strong>📄 {src.metadata.get('source', 'Document')} · Page {src.metadata.get('page', '?')}</strong><br>
                                    {src.page_content}
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer_text,
                            "sources": source_docs,
                        }
                    )
            except Exception as exc:
                if not user_custom_key:
                    st.session_state.default_key_failed = True
                st.error(
                    "Unable to generate a response with the active API key. "
                    "If you are using this shared link and the default quota has expired, "
                    "please paste your own Groq API key in the **API Access** box on the left sidebar and ask again."
                )
