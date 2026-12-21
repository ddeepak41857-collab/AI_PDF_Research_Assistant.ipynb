import streamlit as st
import os
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="AI PDF Research Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI PDF Research Assistant")

st.write(
    "Upload your PDF document and ask questions "
    "to get AI-generated answers."
)

# --------------------------------
# 2. Gemini API Configuration
# --------------------------------

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = st.text_input(
            "Enter Gemini API Key",
            type="password"
        )

if not api_key:
    st.warning("Please enter your Gemini API key.")
    st.stop()

client = genai.Client(api_key=api_key)

# --------------------------------
# 3. Load Embedding Model
# --------------------------------

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# --------------------------------
# 4. PDF Upload
# --------------------------------

uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)

if uploaded_file:

    reader = PdfReader(uploaded_file)

    document_text = ""

    for page in reader.pages:
        document_text += page.extract_text() or ""

    if not document_text.strip():
        st.error("No readable text found in PDF.")
        st.stop()

    st.success("PDF uploaded successfully!")

    # --------------------------------
    # 5. Text Splitting
    # --------------------------------

    chunks = []

    chunk_size = 500
    overlap = 50

    for i in range(
        0,
        len(document_text),
        chunk_size - overlap
    ):

        chunk = document_text[i:i + chunk_size]

        if chunk.strip():
            chunks.append(chunk)

    st.write("Total text chunks:", len(chunks))

    # --------------------------------
    # 6. Generate Embeddings
    # --------------------------------

    with st.spinner("Generating embeddings..."):

        embeddings = model.encode(chunks)

        embeddings = np.array(
            embeddings
        ).astype("float32")

    # Store embeddings using NumPy
document_embeddings = np.array(
    embeddings
).astype("float32")

st.success("Document database created successfully!")

# -------------------------------
# 8. Conversation Management
# -------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# -------------------------------
# 9. Display Chat History
# -------------------------------

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# -------------------------------
# 10. Ask Questions
# -------------------------------

question = st.chat_input(
    "Ask a question about your PDF..."
)

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

 # --------------------------------
 # 10. Ask Questions
 # --------------------------------
    # Ask Questions
    question = st.chat_input(
        "Ask a question about your PDF..."
    )

    if question:
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        # --------------------------------
        # 11. Search Relevant Information
        # --------------------------------
            # Generate question embedding
               question_embedding = model.encode([question])
                  question_vector = np.array(
                      question_embedding[0]
                ).astype("float32")

            # Calculate Euclidean distances
              distances = np.sum(
              (document_embeddings - question_vector) ** 2,
              axis=1
              )

            # Find top 3 relevant chunks
              top_indices = np.argsort(distances)[:3]

            # Retrieve relevant information
             context = "\n".join(
             chunks[i] for i in top_indices
            )



        # --------------------------------
        # 12. Prompt Engineering
        # --------------------------------

        prompt = f"""
        You are an AI PDF Research Assistant.

        Answer the question using only
        the information provided below.

        If the answer is not available,
        say information is not found
        in the document.

        PDF Information:
        {context}

        Conversation History:
        {st.session_state.messages[-6:]}

        User Question:
        {question}

        Give a clear and simple answer.
        """

        # --------------------------------
        # 13. Gemini API Integration
        # --------------------------------

        with st.chat_message("assistant"):

            with st.spinner("AI is generating an answer..."):

                try:

                    response = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=prompt
                    )

                    answer = response.text or (
                        "No answer was generated."
                    )

                    st.markdown(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:

                    st.error(f"API Error: {e}")

    # --------------------------------
    # 14. Clear Chat History
    # --------------------------------

    if st.button("Clear Conversation"):

        st.session_state.messages = []

        st.rerun()

else:

    st.info(
        "Please upload a PDF document to start chatting."
    )

# --------------------------------
# 15. Footer
# --------------------------------

st.divider()

st.caption(
    "Developed as a Generative AI Internship "
    "Capstone Project."
)

st.caption("AI PDF Research Assistant | Python + RAG + Gemini")
