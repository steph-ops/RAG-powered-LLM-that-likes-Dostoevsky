from vectorstore_manager import build_store
from config import FILES
from rag import answer

if __name__ == "__main__":
    # Build fresh vector store each time
    print("Building vector store (this will call Ollama for embeddings)...")
    store = build_store(FILES)

    print("\nRAG system ready! Type your questions below (or 'exit' to quit).\n")
    while True:
        user_input = input("Ask a question: ").strip()
        if not user_input or user_input.lower() in ("exit", "quit"):
            break

        try:
            response = answer(user_input, store)
        except Exception as e:
            print(f"Error while answering: {e}")
            continue

        print("\n--- ANSWER ---\n")
        print(response)
        print("\n")