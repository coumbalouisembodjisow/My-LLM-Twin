
from pathlib import Path


eval_set = [
    {
        "q": "Qu'est-ce que la régression et quel est le rôle du modèle ?",
        "file": "Regression.pdf",
        "page": 2
    },
    {
        "q": "Quelle est la forme mathématique d'un modèle de régression linéaire ?",
        "file": "Regression.pdf",
        "page": 3
    },
    {
        "q": "Qu'est-ce qu'un résidu dans un modèle de régression ?",
        "file": "Regression.pdf",
        "page": 4
    },
    {
        "q": "Comment l'erreur d'un modèle est-elle mesurée sur un jeu de données ?",
        "file": "Regression.pdf",
        "page": 4
    },
    {
        "q": "Quel problème d'optimisation cherche-t-on à résoudre en régression linéaire à deux dimensions ?",
        "file": "Regression.pdf",
        "page": 5
    },
    {
        "q": "Que représentent les matrices alpha et X dans la formulation matricielle de la régression ?",
        "file": "Regression.pdf",
        "page": 5
    },
    {
        "q": "Quelle est la solution en forme fermée du problème des moindres carrés ?",
        "file": "Regression.pdf",
        "page": 6
    },
    {
        "q": "Que représente une feature dans le contexte du Machine Learning ?",
        "file": "Regression.pdf",
        "page": 8
    },
    {
        "q": "Qu'est-ce qu'une feature map et que représente le vecteur phi(x) ?",
        "file": "Regression.pdf",
        "page": 8
    },
    {
        "q": "Comment les caractéristiques catégorielles peuvent-elles être représentées en variables binaires ?",
        "file": "Regression.pdf",
        "page": 8
    }
]


def evaluate_retrieval(vector_store, eval_set, k=5):
    hits = 0
    total = 0

    for item in eval_set:

        total += 1

        results = vector_store.similarity_search_with_score(
            query=item["q"],
            k=k
        )
        
        print(f"\nQuestion : {item['q']}")
        print(f"Page attendue : {item['page']}")

        for position, (doc, score) in enumerate(results, start=1):
            print(
                f"  Rang {position} | "
                f"Fichier : {Path(doc.metadata.get('source', '')).name} | "
                f"Page : {doc.metadata.get('page')} | "
                f"Score : {score:.4f}"
            )

        rank = None

        for position, (doc, score) in enumerate(results, start=1):

            same_file = (
                Path(doc.metadata.get("source", "")).name
                == item["file"]
            )

            same_page = (
                doc.metadata.get("page") == item["page"]
            )

            if same_file and same_page:
                rank = position
                break

        if rank is not None:
            hits += 1

        print(
            f"{'OK  ' if rank else 'MISS'} "
            f"| rang={rank} "
            f"| {item['q']}"
        )

    recall = hits / total if total else 0

    print(f"\nRecall@{k} : {hits}/{total} ({recall:.1%})")

    return recall

def diagnose(vector_store, eval_set, k=5):
    for item in eval_set:
        if item["file"] is None:
            continue

        results = vector_store.similarity_search_with_score(item["q"], k=k)
        retrieved = [(Path(d.metadata["source"]).name, d.metadata["page"], s)
                     for d, s in results]

        exact   = any(f == item["file"] and p == item["page"] for f, p, _ in retrieved)
        near    = any(f == item["file"] and abs(p - item["page"]) <= 1 for f, p, _ in retrieved)
        file_ok = any(f == item["file"] for f, _, _ in retrieved)

        # La page attendue existe-t-elle dans l'index, et avec quel texte ?
        stored = vector_store.get(where={"page": item["page"]}, include=["documents", "metadatas"])
        n_chunks = sum(
            1 for m in stored["metadatas"]
            if Path(m["source"]).name == item["file"]
        )

        print(f"\nQ : {item['q']}")
        print(f"  attendu : {item['file']} p.{item['page']} | chunks indexés pour cette page : {n_chunks}")
        print(f"  exact={exact} | ±1 page={near} | bon fichier={file_ok}")
        for f, p, s in retrieved:
            print(f"    {s:.3f} | {f} p.{p}")