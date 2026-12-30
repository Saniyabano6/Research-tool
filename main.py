
import os
import pickle
import time

import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQAWithSourcesChain
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

st.set_page_config(
    page_title="News Research Tool",
    page_icon="📈",
    layout="wide"
)

VECTOR_STORE_PATH = "vector_index.pkl"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = "llama-3.3-70b-versatile"


# --------------------------------------------------
# UI STYLING
# --------------------------------------------------

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(
            135deg,
            #1e293b 0%,
            #0f172a 50%,
            #1e293b 100%
        );
        color: #f1f5f9;
    }

    section[data-testid="stSidebar"] {
        background: #111827;
        border-right: 1px solid #334155;
    }

    section[data-testid="stSidebar"] * {
        color: #f1f5f9 !important;
    }

    h1, h2, h3 {
        color: #38bdf8 !important;
    }

    .stTextInput input {
        background-color: #1e293b;
        color: #f1f5f9;
        border: 1px solid #334155;
        border-radius: 8px;
    }

    .stButton button {
        background-color: #38bdf8;
        color: #0f172a;
        font-weight: 600;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 1rem;
    }

    .stButton button:hover {
        background-color: #0ea5e9;
        color: white;
    }

    .box {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.5em;
        margin-bottom: 1em;
    }

    .box h2, .box h3 {
        margin-top: 0;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# INITIALIZE MODELS
# --------------------------------------------------

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )


def load_llm():
    groq_api_key = os.getenv("GROQ_API_KEY")

    if not groq_api_key:
        st.error(
            "GROQ_API_KEY is missing. "
            "Add it to your Streamlit Secrets."
        )
        st.stop()

    return ChatGroq(
        model=GROQ_MODEL,
        temperature=0.3,
        max_tokens=1000,
        api_key=groq_api_key
    )


try:
    embeddings = load_embeddings()
    llm = load_llm()

except Exception as e:
    st.error(f"Model initialization failed: {e}")
    st.stop()


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("News Research Tool 📈")

st.markdown(
    """
    Research multiple news articles using AI.

    Enter article URLs, process the content, and ask questions
    to receive answers with source references.
    """
)


# --------------------------------------------------
# SIDEBAR - URL INPUT
# --------------------------------------------------

st.sidebar.title("📰 News Article URLs")

urls = []

for i in range(3):
    url = st.sidebar.text_input(
        f"Article URL {i + 1}",
        key=f"url_{i}"
    )
    urls.append(url.strip())

process_url_clicked = st.sidebar.button(
    "🚀 Process URLs",
    use_container_width=True
)


# --------------------------------------------------
# LOAD AND PROCESS URLS
# --------------------------------------------------

if process_url_clicked:

    valid_urls = [
        url for url in urls
        if url and url.startswith(("http://", "https://"))
    ]

    if not valid_urls:
        st.sidebar.error(
            "Please enter at least one valid URL."
        )

    else:
        try:
            with st.spinner("Loading news articles..."):

                loader = UnstructuredURLLoader(
                    urls=valid_urls
                )

                data = loader.load()

            if not data:
                st.error(
                    "No content could be extracted from these URLs. "
                    "Please check the links."
                )
                st.stop()

            st.success(
                f"Successfully loaded {len(data)} article(s)."
            )

            # Split documents into chunks
            with st.spinner("Splitting article content..."):

                text_splitter = RecursiveCharacterTextSplitter(
                    separators=["\n\n", "\n", ".", ","],
                    chunk_size=1000,
                    chunk_overlap=150
                )

                docs = text_splitter.split_documents(data)

            if not docs:
                st.error(
                    "No text chunks were generated from the articles."
                )
                st.stop()

            # Create FAISS vector store
            with st.spinner("Creating embeddings and FAISS index..."):

                vectorstore = FAISS.from_documents(
                    docs,
                    embeddings
                )

            # Save vector store
            with open(VECTOR_STORE_PATH, "wb") as f:
                pickle.dump(vectorstore, f)

            st.session_state["vectorstore"] = vectorstore

            st.success(
                "Processing complete! You can now ask questions."
            )

            st.info(
                f"Processed {len(docs)} text chunks from "
                f"{len(valid_urls)} article(s)."
            )

        except Exception as e:
            st.error(
                f"Error while processing URLs: {str(e)}"
            )


# --------------------------------------------------
# LOAD EXISTING VECTOR STORE
# --------------------------------------------------

def get_vectorstore():

    if "vectorstore" in st.session_state:
        return st.session_state["vectorstore"]

    if os.path.exists(VECTOR_STORE_PATH):

        try:
            with open(VECTOR_STORE_PATH, "rb") as f:
                vectorstore = pickle.load(f)

            st.session_state["vectorstore"] = vectorstore

            return vectorstore

        except Exception as e:
            st.error(
                f"Could not load the saved vector index: {e}"
            )
            return None

    return None


# --------------------------------------------------
# QUESTION AND ANSWER SECTION
# --------------------------------------------------

st.divider()

st.subheader("💬 Ask Questions About Your Articles")

query = st.text_input(
    "Enter your research question:",
    placeholder="Example: What are the latest developments in AI?"
)

if st.button("🔍 Find Answer"):

    if not query.strip():
        st.warning("Please enter a question.")

    else:
        vectorstore = get_vectorstore()

        if vectorstore is None:
            st.warning(
                "No processed data found. "
                "Enter article URLs and click Process URLs first."
            )

        else:
            try:
                with st.spinner("Researching your question..."):

                    chain = RetrievalQAWithSourcesChain.from_llm(
                        llm=llm,
                        retriever=vectorstore.as_retriever(
                            search_kwargs={"k": 4}
                        ),
                        return_source_documents=False
                    )

                    result = chain.invoke(
                        {"question": query}
                    )

                answer = result.get(
                    "answer",
                    "No answer could be generated."
                )

                sources = result.get("sources", "")

                # Display answer and sources
                answer_col, sources_col = st.columns(
                    [2, 1]
                )

                with answer_col:
                    st.markdown(
                        '<div class="box">',
                        unsafe_allow_html=True
                    )

                    st.header("Answer")
                    st.write(answer)

                    st.markdown(
                        '</div>',
                        unsafe_allow_html=True
                    )

                with sources_col:
                    st.markdown(
                        '<div class="box">',
                        unsafe_allow_html=True
                    )

                    st.subheader("📚 Sources")

                    if sources:
                        for source in sources.split("\n"):
                            if source.strip():
                                st.write(source)
                    else:
                        st.write("No sources returned.")

                    st.markdown(
                        '</div>',
                        unsafe_allow_html=True
                    )

            except Exception as e:
                st.error(
                    f"An error occurred while generating the answer: {str(e)}"
                )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "News Research Tool | Powered by LangChain, "
    "Groq, HuggingFace Embeddings and FAISS"
)
