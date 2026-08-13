import os
from glob import glob
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "docs")
CHROMA_PATH = os.path.join(os.path.dirname(__file__), "..", "chroma_db")

def get_embeddings():
    # Downloads and caches a lightweight, highly accurate local embedding model
    return HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

def load_and_index_docs():
    markdown_files = glob(os.path.join(DOCS_DIR, "*.md"))
    if not markdown_files:
        raise FileNotFoundError(f"No markdown documents found in {DOCS_DIR}")

    documents = []
    for filepath in markdown_files:
        loader = TextLoader(filepath, encoding="utf-8")
        documents.extend(loader.load())

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = text_splitter.split_documents(documents)

    # Store or update local Chroma DB with HuggingFace embeddings
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=get_embeddings(),
        persist_directory=CHROMA_PATH
    )
    return vectorstore

def get_vectorstore():
    if os.path.exists(CHROMA_PATH) and os.listdir(CHROMA_PATH):
        return Chroma(persist_directory=CHROMA_PATH, embedding_function=get_embeddings())
    return load_and_index_docs()