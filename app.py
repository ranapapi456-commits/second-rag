
"""
PDF RAG Assistant
-----------------
Upload a PDF, ask questions, and receive answers based strictly
on the uploaded document using FAISS, Sentence Transformers, and Groq.
"""

import hashlib
from io import BytesIO

import faiss
import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Chat with Your PDF")
st.write(
    "Upload a PDF document and ask questions. "
    "The AI will answer using the uploaded document only."
)


# ============================================================
# 2. SIDEBAR SETTINGS
# ============================================================

with st.sidebar:

    st.header("Document Settings")

    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"]
    )

    # First check Streamlit Cloud secrets.
    try:
        secret_api_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        secret_api_key = ""

    # Use manual input if no secret is configured.
    api_key_input = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="Enter your Groq API key"
    )

    GROQ_API_KEY = secret_api_key or api_key_input

    if secret_api_key:
        st.success("API key loaded from Streamlit Secrets.")
    else:
        st.caption("Enter your Groq API key to start chatting.")

    st.divider()

    st.caption("Chunk size: 800 characters")
    st.caption("Chunk overlap: 100 characters")
    st.caption("Retrieved chunks: 4")


# ============================================================
# 3. LOAD EMBEDDING MODEL
# ============================================================

@st.cache_resource
def load_embedding_model():

    """
    Load the embedding model only once.
    It will be reused for subsequent questions.
    """

    return SentenceTransformer("all-MiniLM-L6-v2")


# ============================================================
# 4. EXTRACT TEXT FROM PDF
# ============================================================

def extract_pdf_text(pdf_bytes):

    """
    Extract text page by page.

    Empty and scanned pages are skipped safely.
    Every extracted page retains its page number.
    """

    reader = PdfReader(BytesIO(pdf_bytes))

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        try:
            text = page.extract_text() or ""

        except Exception:
            text = ""

        text = " ".join(text.split())

        if text.strip():

            pages.append({
                "page": page_number,
                "text": text
            })

    return pages


# ============================================================
# 5. SPLIT TEXT INTO OVERLAPPING CHUNKS
# ============================================================

def create_chunks(pages):

    """
    Split PDF text into chunks of 800 characters
    with 100 characters of overlap.

    Each chunk includes its original page number.
    """

    chunk_size = 800
    overlap = 100

    step = chunk_size - overlap

    chunks = []

    for page in pages:

        page_number = page["page"]
        text = page["text"]

        for start in range(0, len(text), step):

            chunk_text = text[start:start + chunk_size].strip()

            if chunk_text:

                chunks.append(
                    f"[Page {page_number}] {chunk_text}"
                )

    return chunks


# ============================================================
# 6. CREATE AND CACHE FAISS INDEX
# ============================================================

@st.cache_resource(show_spinner="Processing PDF and creating vector index...")

def create_faiss_index(pdf_bytes, file_name):

    """
    Create embeddings and FAISS index.

    Streamlit caches the index using PDF bytes and filename.
    The same PDF will not need to be indexed again.
    """

    pages = extract_pdf_text(pdf_bytes)

    chunks = create_chunks(pages)

    if not chunks:

        raise ValueError(
            "No readable text found. This PDF may be scanned "
            "or image-based. Please upload a searchable PDF."
        )

    model = load_embedding_model()

    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        show_progress_bar=False
    ).astype("float32")

    # Normalize embeddings for cosine similarity.
    faiss.normalize_L2(embeddings)

    # Create FAISS index.
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index, chunks


# ============================================================
# 7. RETRIEVE RELEVANT DOCUMENT CHUNKS
# ============================================================

def retrieve_chunks(question, index, chunks):

    """
    Retrieve the four most relevant chunks
    from the uploaded PDF.
    """

    model = load_embedding_model()

    question_embedding = model.encode(
        [question],
        convert_to_numpy=True
    ).astype("float32")

    faiss.normalize_L2(question_embedding)

    k = min(4, len(chunks))

    distances, indices = index.search(
        question_embedding,
        k
    )

    retrieved_chunks = []

    for idx in indices[0]:

        if 0 <= idx < len(chunks):

            retrieved_chunks.append(chunks[idx])

    return retrieved_chunks


# ============================================================
# 8. GROQ AI GENERATOR
# ============================================================

SYSTEM_PROMPT = """
You are a professional PDF question-answering assistant.

Your task is to answer questions STRICTLY using the
retrieved context from the uploaded PDF.

STRICT RULES:

1. Use ONLY the information provided in the retrieved context.

2. Never use external knowledge, assumptions, or information
   from your own training data.

3. Cite the relevant page number using this exact format:
   [Page X]

4. Never invent page numbers or citations.

5. If the requested information is not available in the
   retrieved context, respond exactly:

   I could not find this information in the uploaded document

6. If only partial information is available, clearly explain
   what the document confirms and what it does not mention.

7. Keep answers clear, accurate, and beginner-friendly.
"""


def generate_answer(question, retrieved_chunks, api_key):

    """
    Send retrieved PDF context and user question to Groq.
    """

    client = Groq(api_key=api_key)

    context = "\n\n".join(retrieved_chunks)

    response = client.chat.completions.create(

        model="llama-3.1-8b-instant",

        temperature=0.1,

        messages=[

            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },

            {
                "role": "user",
                "content": f"""
                RETRIEVED PDF CONTEXT:

                {context}

                USER QUESTION:

                {question}

                Answer strictly using the retrieved context.
                """
            }

        ]
    )

    return response.choices[0].message.content.strip()


# ============================================================
# 9. SESSION STATE
# ============================================================

if "messages" not in st.session_state:

    st.session_state.messages = []

if "active_document" not in st.session_state:

    st.session_state.active_document = None


# ============================================================
# 10. PROCESS UPLOADED PDF
# ============================================================

if uploaded_file is None:

    st.info("Please upload a PDF document from the sidebar.")

    st.stop()


pdf_bytes = uploaded_file.getvalue()

# Generate a unique document identifier.
document_id = hashlib.sha256(
    uploaded_file.name.encode() + pdf_bytes
).hexdigest()


# Clear conversation when a new PDF is uploaded.
if st.session_state.active_document != document_id:

    st.session_state.messages = []

    st.session_state.active_document = document_id


try:

    faiss_index, document_chunks = create_faiss_index(
        pdf_bytes,
        uploaded_file.name
    )

except Exception as error:

    st.error(f"PDF processing error: {error}")

    st.stop()


st.success(
    f"PDF successfully processed! "
    f"Total searchable chunks: {len(document_chunks)}"
)


# ============================================================
# 11. DISPLAY PREVIOUS CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            with st.expander("View Retrieved RAG Chunks"):

                for number, chunk in enumerate(
                    message.get("retrieved_chunks", []),
                    start=1
                ):

                    st.markdown(f"**Chunk {number}**")

                    st.code(chunk, language="text")


# ============================================================
# 12. CHAT INPUT
# ============================================================

question = st.chat_input(
    "Ask a question about your PDF..."
)


if question:

    # Display user question.
    st.session_state.messages.append({

        "role": "user",
        "content": question

    })

    with st.chat_message("user"):

        st.markdown(question)


    if not GROQ_API_KEY:

        st.warning(
            "Please enter your Groq API key in the sidebar."
        )

        st.stop()


    try:

        # Retrieve relevant PDF chunks.
        retrieved_chunks = retrieve_chunks(
            question,
            faiss_index,
            document_chunks
        )


        # Generate AI response.
        with st.chat_message("assistant"):

            with st.spinner("Finding the answer..."):

                answer = generate_answer(
                    question,
                    retrieved_chunks,
                    GROQ_API_KEY
                )

            st.markdown(answer)


            # Display exact retrieved chunks.
            with st.expander("View Retrieved RAG Chunks"):

                for number, chunk in enumerate(
                    retrieved_chunks,
                    start=1
                ):

                    st.markdown(f"**Chunk {number}**")

                    st.code(chunk, language="text")


        # Save assistant response and retrieved chunks.
        st.session_state.messages.append({

            "role": "assistant",
            "content": answer,
            "retrieved_chunks": retrieved_chunks

        })


    except Exception as error:

        st.error(
            f"Something went wrong: {error}"
        )


# ============================================================
# 13. CLEAR CHAT
# ============================================================

with st.sidebar:

    if st.button("Clear Conversation", use_container_width=True):

        st.session_state.messages = []

        st.rerun()
