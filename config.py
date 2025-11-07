# config.py
PDF_PATH = "document.pdf"
VECTORSTORE_DUMP = "my_store.dump"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 75

EMBED_MODEL_NAME = "nomic-embed-text"
LLM_MODEL_NAME = "llama3:8b" 

RETRIEVE_K = 3
MIN_CONTENT_LENGTH = 20
TEMPERATURE = 0.2

FILES = [
    "document.pdf"
]