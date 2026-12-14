import re
from langchain_core.documents import Document

def clean_text(docs):
    cleaned = []
    for d in docs:
        text = d.page_content
        # 1. Supprimer les blocs Base64 LaTeXiT embarqués dans certains PDFs Mac
        text = re.sub(r"<latexit[^>]*>.*?</latexit>", "", text, flags=re.DOTALL)
        text = re.sub(r't\s+sha1_base64="[^"]*">.*?</latexit>', "", text, flags=re.DOTALL)
        # 0. Corriger les apostrophes/ligatures corrompues par PyMuPDF (\x01 -> ')
        text = text.replace("\x01", "'").replace("ﬁ", "fi").replace("ﬂ", "fl")

        # 1. Supprimer e-mails et numéros de slide isolés
        text = re.sub(r"\S+@\S+\.\S+", "", text)
        text = re.sub(r"(?m)^\s*\d{1,3}\s*$", "", text)

        # 2. Mots coupés en fin de ligne et espaces multiples (sans supprimer les lignes courtes)
        text = re.sub(r"-\n(\w)", r"\1", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()

        cleaned.append(Document(page_content=text, metadata=d.metadata))
    return cleaned