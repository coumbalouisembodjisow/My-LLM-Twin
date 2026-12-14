from src.generation.llm import generate

def translate_query(question, model="qwen2.5:7b"):
    messages = [
        {"role": "system", "content": "Translate the user's question into English. Keep technical machine learning terms. Output only the translation."},
        {"role": "user", "content": question},
    ]
    return generate(messages, model=model).strip()

def retriever(vector_store, query: str, k: int = 6, fetch_k: int = 12):
    """Recherche hybride bilingue avec déduplication par contenu et priorité linguistique."""
    english_query = translate_query(query)
    best = {}

    # 1. Recherche dans la langue d'origine (prioritaire)
    for doc, score in vector_store.similarity_search_with_score(query, k=fetch_k):
        key = hash(doc.page_content)
        if key not in best or score < best[key][1]:
            best[key] = (doc, score)

    # 2. Recherche sur la requête traduite avec légère pénalité (+0.02)
    # pour éviter qu'un cours EN n'écrase un cours FR de pertinence équivalente
    for doc, score in vector_store.similarity_search_with_score(english_query, k=fetch_k):
        key = hash(doc.page_content)
        adjusted_score = score + 0.02
        if key not in best or adjusted_score < best[key][1]:
            best[key] = (doc, adjusted_score)

    return sorted(best.values(), key=lambda x: x[1])[:k]