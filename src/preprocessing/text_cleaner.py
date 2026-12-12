import re
from langchain_core.documents import Document

def clean_text(docs):
    cleaned = []
    for d in docs:
        text = d.page_content

        # 1. en-têtes répétés (e-mail) et ligne qui ne contient qu'un numéro de slide
        text = re.sub(r"\S+@\S+\.\S+", "", text)
        text = re.sub(r"(?m)^\s*\d{1,3}\s*$", "", text)

        # 2. lignes de 1 à 2 caractères (résidus de schémas : x, 1, », ...)
        text = "\n".join(l for l in text.split("\n") if len(l.strip()) > 2)

        # 3. mots coupés en fin de ligne, espaces multiples
        text = re.sub(r"-\n(\w)", r"\1", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()

        cleaned.append(Document(page_content=text, metadata=d.metadata))
    return cleaned