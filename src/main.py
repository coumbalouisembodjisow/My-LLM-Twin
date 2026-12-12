from vector_store.chroma_manager import initialize_vector_store
from retrieval.retriever import retriever
from generation.prompt import build_prompt
from generation.llm import generate


def ask_question(question, vector_store):

    # Recherche des chunks pertinents
    retrieved_docs = retriever(vector_store, question)

    # Construction des messages
    messages = build_prompt(question, retrieved_docs)

    # Génération de la réponse
    answer = generate(messages)

    return answer, retrieved_docs


if __name__ == "__main__":

    vector_store = initialize_vector_store()

    question = input("Pose ta question : ")

    answer, retrieved_docs = ask_question(question, vector_store)

    print("\nRéponse de My-LLM-Twin :\n")
    print(answer)
    print("\nSources documentaires :\n")

    sources = set()

    for doc, score in retrieved_docs:

        source = doc.metadata.get("source", "Source inconnue")
        page = doc.metadata.get("page")

        filename = source.replace("\\", "/").split("/")[-1]
        page_number = page + 1 if page is not None else "Non précisée"

        sources.add((filename, page_number))

    for i, (filename, page_number) in enumerate(sorted(sources), start=1):
        print(f"{i}. {filename} — page {page_number}")