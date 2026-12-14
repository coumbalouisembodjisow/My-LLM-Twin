from langchain_huggingface import HuggingFaceEmbeddings


class E5Embeddings(HuggingFaceEmbeddings):
    """Ajoute les préfixes exigés par le modèle intfloat/multilingual-e5-base."""

    def embed_documents(self, texts):
        return super().embed_documents([f"passage: {t}" for t in texts])

    def embed_query(self, text):
        return super().embed_query(f"query: {text}")


_embeddings = None


def get_embeddings():
    """Charge le modèle e5 une seule fois en mémoire."""
    global _embeddings
    if _embeddings is None:
        _embeddings = E5Embeddings(
            model_name="intfloat/multilingual-e5-base",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings