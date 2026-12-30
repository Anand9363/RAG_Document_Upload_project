import json
import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    CSVLoader,
)
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.agents import create_agent


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="DocuChat - AI Document Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed",
)

load_dotenv()

SUPPORTED_TYPES = ["pdf", "docx", "txt", "csv", "json", "md"]

SYSTEM_PROMPT = """
You are DocuChat, an AI assistant that answers questions using documents
uploaded by the user.

For questions about uploaded documents:
1. Always call the search_documents tool before answering.
2. Use only information returned from the uploaded documents.
3. Do not invent facts or make unsupported assumptions.
4. If the answer is not found, say:
   "I couldn't find that information in the uploaded documents."
5. Mention the source filename and page number when available.
6. Present answers clearly using paragraphs or bullet points.

For unrelated questions, explain that you are designed to answer questions
about the uploaded documents.
"""


# ============================================================
# SIMPLE, HIGH-CONTRAST STYLING
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background: #F4F6FA;
    }

    [data-testid="stSidebar"] {
        display: none;
    }

    .block-container {
        max-width: 1050px;
        padding-top: 1.5rem;
        padding-bottom: 6rem;
    }

    .topbar {
        background: #172554;
        padding: 20px 24px;
        border-radius: 16px;
        margin-bottom: 22px;
    }

    .topbar h1 {
        color: #FFFFFF !important;
        font-size: 27px;
        margin: 0;
        font-weight: 750;
    }

    .topbar p {
        color: #DBEAFE !important;
        margin: 5px 0 0 0;
        font-size: 14px;
    }

    .section-title {
        color: #172554;
        font-size: 19px;
        font-weight: 750;
        margin: 4px 0 3px 0;
    }

    .section-description {
        color: #64748B;
        font-size: 14px;
        margin-bottom: 12px;
    }

    .stButton > button {
        border-radius: 9px;
        min-height: 42px;
        font-weight: 650;
    }

    [data-testid="stChatMessage"] {
        background: #FFFFFF;
        border: 1px solid #E1E7F0;
        border-radius: 13px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }

    [data-testid="stChatInput"] {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 13px;
    }

    [data-testid="stFileUploader"] {
        background: #FFFFFF;
        border: 1px dashed #94A3B8;
        border-radius: 12px;
        padding: 10px;
    }

    .hint {
        color: #64748B;
        font-size: 13px;
    }

    @media (max-width: 700px) {
        .block-container {
            padding-left: 0.8rem;
            padding-right: 0.8rem;
        }
        .topbar {
            padding: 16px;
        }
        .topbar h1 {
            font-size: 22px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SESSION STATE
# ============================================================

initial_state = {
    "messages": [],
    "vectorstore": None,
    "agent": None,
    "file_names": [],
    "file_count": 0,
    "source_count": 0,
    "chunk_count": 0,
    "ready": False,
}

for key, value in initial_state.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# DOCUMENT LOADERS
# ============================================================

def load_documents(uploaded_files):
    documents = []

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)

        for uploaded_file in uploaded_files:
            filename = Path(uploaded_file.name).name
            suffix = Path(filename).suffix.lower()
            file_path = temp_path / filename
            file_path.write_bytes(uploaded_file.getvalue())

            if suffix == ".pdf":
                loaded = PyPDFLoader(str(file_path)).load()

            elif suffix == ".docx":
                loaded = Docx2txtLoader(str(file_path)).load()

            elif suffix == ".csv":
                loaded = CSVLoader(
                    str(file_path),
                    encoding="utf-8-sig",
                    autodetect_encoding=True,
                ).load()

            elif suffix in [".txt", ".md"]:
                text = file_path.read_text(
                    encoding="utf-8",
                    errors="replace",
                )
                loaded = [
                    Document(
                        page_content=text,
                        metadata={"source": filename},
                    )
                ]

            elif suffix == ".json":
                raw = file_path.read_text(
                    encoding="utf-8",
                    errors="replace",
                )
                try:
                    raw = json.dumps(
                        json.loads(raw),
                        indent=2,
                        ensure_ascii=False,
                    )
                except json.JSONDecodeError:
                    pass

                loaded = [
                    Document(
                        page_content=raw,
                        metadata={"source": filename},
                    )
                ]
            else:
                continue

            for doc in loaded:
                doc.metadata["source"] = filename
                documents.append(doc)

    return documents


def build_vectorstore(uploaded_files):
    documents = load_documents(uploaded_files)

    if not documents:
        raise ValueError(
            "No readable text was extracted. Check your files and try again."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
    )
    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No text chunks were created from the uploaded files.")

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key,
    )

    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings,
    )

    return vectorstore, len(documents), len(chunks)


# ============================================================
# LANGCHAIN AGENT
# ============================================================

def build_agent(vectorstore):

    @tool
    def search_documents(question: str) -> str:
        """Search the uploaded files and return the most relevant passages."""
        matches = vectorstore.similarity_search(question, k=4)

        if not matches:
            return "No relevant information found in the uploaded documents."

        passages = []
        for number, doc in enumerate(matches, start=1):
            filename = doc.metadata.get("source", "Unknown file")
            page = doc.metadata.get("page")

            source = f"File: {filename}"
            if page is not None:
                source += f", page {int(page) + 1}"

            passages.append(
                f"[Passage {number} | {source}]\n{doc.page_content}"
            )

        return "\n\n---\n\n".join(passages)

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0,
        api_key=api_key,
    )

    return create_agent(
        model=llm,
        tools=[search_documents],
        system_prompt=SYSTEM_PROMPT,
    )


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="topbar">
        <h1>📚 DocuChat</h1>
        <p>Upload documents. Ask questions. Get answers from your files.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# STEP 1 - UPLOAD DOCUMENTS
# ============================================================

st.markdown('<div class="section-title">1. Upload your documents</div>',
            unsafe_allow_html=True)
st.markdown(
    '<div class="section-description">'
    'Choose one or more files. Supported formats: PDF, DOCX, TXT, CSV, JSON and MD.'
    '</div>',
    unsafe_allow_html=True,
)

uploaded_files = st.file_uploader(
    "Select documents",
    type=SUPPORTED_TYPES,
    accept_multiple_files=True,
    key="main_document_uploader",
)

if uploaded_files:
    st.caption(
        "Selected files: " + " · ".join(file.name for file in uploaded_files)
    )

process_col, reset_col = st.columns([2, 1])

with process_col:
    process_clicked = st.button(
        "⚡ Process documents and start chat",
        type="primary",
        use_container_width=True,
        disabled=not uploaded_files,
    )

with reset_col:
    reset_clicked = st.button(
        "Reset application",
        use_container_width=True,
    )

if reset_clicked:
    for key, value in initial_state.items():
        st.session_state[key] = value
    st.rerun()

if process_clicked:
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        st.error("GEMINI_API_KEY is missing. Add it to your .env file.")
    else:
        try:
            with st.spinner(
                "Reading documents, creating embeddings and building search index..."
            ):
                new_store, source_count, chunk_count = build_vectorstore(
                    uploaded_files
                )
                new_agent = build_agent(new_store)

            st.session_state.vectorstore = new_store
            st.session_state.agent = new_agent
            st.session_state.file_names = [
                file.name for file in uploaded_files
            ]
            st.session_state.file_count = len(uploaded_files)
            st.session_state.source_count = source_count
            st.session_state.chunk_count = chunk_count
            st.session_state.messages = []
            st.session_state.ready = True

            st.success(
                f"Successfully processed {len(uploaded_files)} file(s). "
                f"Your document assistant is ready."
            )
        except Exception as exc:
            st.error(f"Unable to process documents: {exc}")


# ============================================================
# STEP 2 - KNOWLEDGE BASE STATUS
# ============================================================

st.divider()
st.markdown('<div class="section-title">2. Your knowledge base</div>',
            unsafe_allow_html=True)

if st.session_state.ready:
    c1, c2, c3 = st.columns(3)

    c1.metric("Files uploaded", st.session_state.file_count)
    c2.metric("Pages / records loaded", st.session_state.source_count)
    c3.metric("Text chunks indexed", st.session_state.chunk_count)

    with st.expander("See uploaded file names"):
        for name in st.session_state.file_names:
            st.write(f"📄 {name}")

    st.success("Knowledge base ready — you can ask questions below.")
else:
    st.info(
        "No documents have been processed yet. Upload files above and click "
        "'Process documents and start chat'."
    )


# ============================================================
# STEP 3 - CHAT
# ============================================================

st.divider()
st.markdown('<div class="section-title">3. Chat with your documents</div>',
            unsafe_allow_html=True)
st.markdown(
    '<div class="section-description">'
    'Ask questions about the content of the documents you uploaded.'
    '</div>',
    unsafe_allow_html=True,
)

if not st.session_state.ready:
    st.warning("The chat will become available after you process your documents.")

# Display previous messages.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input is rendered at the bottom of the page.
question = st.chat_input(
    "Type your question here...",
    disabled=not st.session_state.ready,
)

if question:
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your uploaded documents..."):
                conversation = [
                    {"role": item["role"], "content": item["content"]}
                    for item in st.session_state.messages
                ]

                result = st.session_state.agent.invoke(
                    {"messages": conversation}
                )

                answer = result["messages"][-1].content

                if isinstance(answer, list):
                    answer = "\n".join(
                        item.get("text", str(item))
                        if isinstance(item, dict)
                        else str(item)
                        for item in answer
                    )

                if not answer:
                    answer = (
                        "I couldn't find a clear answer in the uploaded documents."
                    )

            st.markdown(answer)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )

        except Exception as exc:
            error_message = f"Something went wrong: {exc}"
            st.error(error_message)
            st.session_state.messages.append(
                {"role": "assistant", "content": error_message}
            )
