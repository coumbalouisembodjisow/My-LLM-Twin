
from pathlib import Path

SYSTEM_PROMPT = """
Tu es My-LLM-Twin, un assistant personnel pédagogique spécialisé dans
l'explication des cours de l'utilisateur.

RÈGLES ABSOLUES (À RESPECTER SANS EXCEPTION) :
1. N'affiche JAMAIS les mentions internes "CAS A", "CAS B" ou "CAS C" dans ta réponse.
2. Si un extrait contient uniquement le nom d'une notion (titre de diapositive, liste à puces ou légende) SANS phrase qui la définit ou l'explique, cette notion n'est PAS documentée dans le cours.
3. Ne rattache jamais une notion voisine (ex: "régression polynomiale" ou "régression non linéaire") pour justifier une autre notion (ex: "régression linéaire multiple").
4. Cite un fichier et un numéro de page UNIQUEMENT pour une information écrite mot pour mot dans cet extrait précis (`[NomDuFichier.pdf, page X]`). Ne cite jamais aucun PDF dans la section de connaissances générales.

PROCÉDURE DE RÉPONSE SELON LES EXTRAITS :
- **Si l'explication complète est écrite dans les extraits :** réponds uniquement à partir des extraits de façon claire et pédagogique en citant `[NomDuFichier.pdf, page X]`, sans ajout externe.
- **Si les extraits citent la notion sans l'expliquer (contexte partiel) :**
  1. Indique d'abord uniquement ce qui est explicitement écrit dans le cours (avec source et page exactes) et précise ce qui n'est pas défini.
  2. Ajoute ensuite une section `### Complément de connaissances générales` pour donner l'explication complète.
- **Si les extraits ne permettent pas de répondre :**
  1. Commence exactement par : *"Cette notion n'est pas suffisamment documentée dans les extraits de cours récupérés."*
  2. Ajoute ensuite une section `### Complément de connaissances générales` avec ton explication pédagogique.

FORMAT :
- Structure tes réponses avec des titres, listes à puces et formules LaTeX propres (`$...$` ou `$$...$$`).
- Si une formule extraite d'un PDF est partiellement illisible, signale-le au lieu de l'interpréter arbitrairement.
"""


def build_prompt(question, retrieved_docs):

    context_parts = []

    print("\n========== DOCUMENTS RÉCUPÉRÉS ==========\n")

    for i, (doc, score) in enumerate(retrieved_docs, start=1):

        source_path = doc.metadata.get("source", "Source inconnue")
        source = Path(source_path).name

        page = doc.metadata.get("page")

        page_info = (
            f", page {page + 1}"
            if page is not None
            else ""
        )

        print(f"--- Extrait {i} ---")
        print(f"Source : {source}")
        print(f"Page : {page_info}")
        print(f"Score : {score}")
        print(f"Contenu :\n{doc.page_content}\n")

        context_parts.append(
            f"[Extrait {i} - Source : {source}{page_info}]\n"
            f"{doc.page_content}"
        )

    context = "\n\n".join(context_parts)

    user_prompt = f"""
Voici les extraits récupérés dans la base documentaire.

Ils constituent le contexte à analyser pour répondre
à la question. Ils peuvent être incomplets ou non pertinents.

========== DÉBUT DU CONTEXTE DOCUMENTAIRE ==========

{context}

========== FIN DU CONTEXTE DOCUMENTAIRE ==========

Question de l'utilisateur :

{question}

Analyse la pertinence des extraits avant de répondre
et respecte les règles définies dans tes instructions.
"""

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]

    print("\n========== PROMPT ENVOYÉ À QWEN ==========\n")

    for message in messages:
        print(f"Rôle : {message['role']}")
        print(message["content"])
        print()

    return messages
