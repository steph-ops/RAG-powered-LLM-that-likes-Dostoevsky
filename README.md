# RAG Project

Small Retrieval-Augmented Generation (RAG) example that ingests local documents (PDF, TXT, Excel), builds an in-memory vector store, and answers user queries using an Ollama LLM + embeddings.

## Quick start

1. Create a virtual environment (Python 3.10+):
   python -m venv .venv && .venv\Scripts\activate
2. Install dependencies:
   pip install -r requirements.txt
3. Edit `config.py` to point `FILES` to your documents and set model names if needed.
4. Run the app:
   python app.py

## Notes

- Requires Ollama runtime for `langchain-ollama` models and embeddings.
- The project uses an in-memory vector store (dumped to `my_store.dump`) and tracks ingested files in `ingested_files.json`.

## License

Add a license as appropriate.
