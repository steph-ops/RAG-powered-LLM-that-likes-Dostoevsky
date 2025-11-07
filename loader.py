# loader.py
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from config import CHUNK_SIZE, CHUNK_OVERLAP

# loaders.py
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
import pandas as pd

def load_pdf(file_path: str) -> list[Document]:
    loader = PyPDFLoader(file_path)
    return loader.load()

def load_txt(file_path: str) -> list[Document]:
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    return [Document(page_content=text, metadata={"source": file_path})]

def load_excel(file_path: str, sheet_name=None) -> list[Document]:
    """
    Load Excel file into Documents.
    - If sheet_name=None -> load all sheets.
    - Each column becomes a separate Document.
    """
    df_or_dict = pd.read_excel(file_path, sheet_name=sheet_name)

    docs = []

    if isinstance(df_or_dict, dict):  # multiple sheets
        for sheet, df in df_or_dict.items():
            for col in df.columns:
                content = df[col].astype(str).str.cat(sep="\n")
                docs.append(Document(
                    page_content=content,
                    metadata={"source": f"{Path(file_path).name}:{sheet}:{col}"}
                ))
    else:  # single sheet
        df = df_or_dict
        for col in df.columns:
            content = df[col].astype(str).str.cat(sep="\n")
            docs.append(Document(
                page_content=content,
                metadata={"source": f"{Path(file_path).name}:{col}"}
            ))

    return docs

def load_file(file_path: str) -> list[Document]:
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        return load_pdf(file_path)
    elif ext == ".txt":
        return load_txt(file_path)
    elif ext in [".xls", ".xlsx"]:
        return load_excel(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

def split_documents(pages: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    docs = []
    for page in pages:
        docs.extend(splitter.split_documents([page]))
    return docs
