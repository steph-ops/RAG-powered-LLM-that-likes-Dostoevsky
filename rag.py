# rag.py
from langchain_ollama import ChatOllama
from config import LLM_MODEL_NAME, RETRIEVE_K, MIN_CONTENT_LENGTH, TEMPERATURE

def answer(query: str, vectorstore, llm_model_name: str = LLM_MODEL_NAME, k: int = RETRIEVE_K):
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    # Try two ways to get documents
    try:
        docs = retriever.invoke(query)
    except Exception:
        docs = retriever._get_relevant_documents(query)

    relevant_docs = [d for d in docs if len(d.page_content.strip()) > MIN_CONTENT_LENGTH]

    chat = ChatOllama(model=llm_model_name, temperature=TEMPERATURE)

    if relevant_docs:
        context = "\n\n".join([d.page_content for d in relevant_docs])
        prompt = f"""You analyze and interpret Dostoevsky’s *The Dream of a Ridiculous Man* using the retrieved passages. Be precise, insightful, and faithful to the book.

Context:
{context}

Question: {query}
Answer:"""
    else:
        prompt = query

    resp = chat.invoke(prompt)
    return resp.content
