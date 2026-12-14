from src.generation.llm import generate

def translate_query(question, model="qwen2.5:7b"):
    messages = [
        {"role": "system", "content": "Translate the user's question into English. Keep technical machine learning terms. Output only the translation."},
        {"role": "user", "content": question},
    ]
    return generate(messages, model=model).strip()

def retriever(vector_store, query, k=4, fetch_k=10):
    english = translate_query(query)
    best = {}
    for q in (query, english):                     # on cherche avec les deux versions
        for doc, score in vector_store.similarity_search_with_score(q, k=fetch_k):
            key = (doc.metadata["source"], doc.metadata["page"], hash(doc.page_content))
            if key not in best or score < best[key][1]:
                best[key] = (doc, score)
    return sorted(best.values(), key=lambda x: x[1])[:k]