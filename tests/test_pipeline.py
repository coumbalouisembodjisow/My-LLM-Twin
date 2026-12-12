from src.ingestion.pdf_extractor import pdf_extractor
from src.preprocessing.text_cleaner import clean_text
from src.chunking.text_chunker import text_chunker
from src.embeddings.embedding_model import embedding_model, load_embedding_model
from src.vector_store.chroma_manager import *
from src.ingestion.multi_pdf_ingestion import multi_pdf_ingestion
from collections import Counter
from src.retrieval.retriever import retriever
import numpy as np

# if __name__=="__main__":
#     file=r"C:\Users\lenovo\My-LLM-Twin\data\raw\courses\Machine_Learning\Regression.pdf"
#     extracted_doc=pdf_extractor(file)
#     print(extracted_doc)
#     cleaned_docs=clean_text(extracted_doc)
#     chunks=text_chunker(cleaned_docs)
#     print("Extraction :", extracted_doc[0].metadata)
#     print("Nettoyage :", cleaned_docs[0].metadata)
#     print("Chunking :", chunks[0].metadata)
#     # print("Recursive chunking===================================================================")
#     # print(chunks)
#     # print("Number of chunks==========")
#     # print(len(chunks))
#     # for i, chunk in enumerate(chunks):
#     #     print(f"Chunk {i} : {len(chunk.page_content)} caractères")
        
#     # print("Texte extrait :", len(extraction[0].page_content))
#     # print("Texte nettoyé :", len(cleaned_docs[0].page_content))
#     # vector_store=add_documents_to_store(initialize_vector_store(),chunks)
    
#     courses_dir=r"C:\Users\lenovo\My-LLM-Twin\data\raw\courses"
#     vector_store = multi_pdf_ingestion(courses_dir)
#     result = vector_store.get()
#     print("Nombre total de chunks :", len(result["ids"]))

#     chunks_per_pdf = Counter(
#         metadata["source"] for metadata in result["metadatas"]
#     )

#     print("\nNombre de chunks par PDF :")
#     for pdf, count in chunks_per_pdf.items():
#         print(f"{pdf}: {count} chunks")
#     print("==============Retrieval=================")
#     documents_retrieved=retriever(vector_store, "Rétropropagation du gradient : quelles sont les étapes de l'algorithme ?")
#     for doc, score in documents_retrieved:
#         print(f"* [SIM={score:3f}] {doc.page_content} [{doc.metadata}]")
    

from collections import Counter

courses_dir = r"C:\Users\lenovo\My-LLM-Twin\data\raw\courses"

# Les deux configurations à comparer
experiments = [
   
    {
        "name": "Cosine",
        "collection_name": "courses_e5",
        "distance_metric": "cosine"
    }
]

# Même jeu de requêtes pour les deux expériences
queries = [
    "Quelle est la différence entre la régression linéaire simple et la régression linéaire multiple ?",
    "Quel est l'objectif d'une fonction de coût quadratique dans un problème de régression ?",
    "Quelles sont les étapes de l'algorithme de rétropropagation du gradient dans un réseau de neurones ?",
    "Rétropropagation du gradient : quelles sont les étapes de l'algorithme ?"
]


def run_experiment(experiment):
    print("\n" + "=" * 70)
    print(f"EXPERIENCE : {experiment['name']}")
    print("=" * 70)

    vector_store = multi_pdf_ingestion(
        courses_dir,
        collection_name=experiment["collection_name"],
        distance_metric=experiment["distance_metric"]
    )

    # Vérification du corpus
    result = vector_store.get()

    print("\nNombre total de chunks :", len(result["ids"]))

    chunks_per_pdf = Counter(
        metadata["source"] for metadata in result["metadatas"]
    )

    print("\nNombre de chunks par PDF :")
    for pdf, count in sorted(chunks_per_pdf.items()):
        print(f"{pdf}: {count}")

    # Tests de retrieval
    print("\n" + "-" * 70)
    print("RETRIEVAL")
    print("-" * 70)

    for i, query in enumerate(queries, start=1):
        print(f"\nTEST {i} : {query}")

        documents_retrieved = retriever(vector_store, query)

        for rank, (doc, score) in enumerate(documents_retrieved, start=1):
            print(f"\nRang {rank} | Distance : {score:.6f}")
            print(f"Source : {doc.metadata.get('source')}")
            print(f"Page : {doc.metadata.get('page')}")
            print(f"Contenu : {doc.page_content}")


    print("\n" + "-" * 70)
    print("CHUNK SIZE ANALYSIS")
    print("-" * 70)
    
        
        # Récupérer les chunks
    chunks = vector_store.get()["documents"]

    # Calculer la longueur de chaque chunk en caractères
    lengths = [len(chunk) for chunk in chunks]

    # Statistiques descriptives
    print(f"Nombre de chunks : {len(lengths)}")
    print(f"Longueur minimale : {min(lengths)} caractères")
    print(f"Longueur maximale : {max(lengths)} caractères")
    print(f"Longueur moyenne : {np.mean(lengths):.2f} caractères")
    print(f"Médiane : {np.median(lengths):.2f} caractères")

    # Répartition par intervalles
    intervals = {
        "< 100": sum(length < 100 for length in lengths),
        "100–299": sum(100 <= length < 300 for length in lengths),
        "300–499": sum(300 <= length < 500 for length in lengths),
        "≥ 500": sum(length >= 500 for length in lengths)
    }

    print("\nRépartition des chunks :")
    for interval, count in intervals.items():
        print(f"{interval} caractères : {count} chunks ({count / len(lengths) * 100:.1f} %)")
for experiment in experiments:
    run_experiment(experiment)
