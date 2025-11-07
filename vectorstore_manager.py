from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredExcelLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from embeddings import get_embeddings
from langchain_core.documents import Document
from config import CHUNK_SIZE, CHUNK_OVERLAP
import os


def load_file(file_path):
    """Load PDF, TXT, or Excel file and return documents."""
    ext = file_path.lower()

    if ext.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    elif ext.endswith(".txt"):
        loader = TextLoader(file_path)
    elif ext.endswith(".xls") or ext.endswith(".xlsx"):
        loader = UnstructuredExcelLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_path}")

    docs = loader.load()
    print(f"Loaded {len(docs)} documents from {file_path}")
    return docs


def build_store(files):
    """Load all files, chunk them, and build an in-memory vector store."""
    all_docs: list[Document] = []

    for file_path in files:
        if not os.path.exists(file_path):
            print(f"⚠️ File not found: {file_path}")
            continue
        all_docs.extend(load_file(file_path))

    if not all_docs:
        raise ValueError("No documents were loaded!")

    # Chunking
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(all_docs)

    # Create embeddings and store
    embed_model = get_embeddings()
    vectorstore = InMemoryVectorStore.from_documents(chunks, embed_model)

    print(f"✅ Loaded {len(files)} files → {len(all_docs)} docs → {len(chunks)} chunks")
    return vectorstore
