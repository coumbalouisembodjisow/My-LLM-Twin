from sentence_transformers import SentenceTransformer

def load_embedding_model():
    return SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


def embedding_model(chunks, model):
    documents=[chunk.page_content for chunk in chunks]
    embeddings=model.encode(documents)
    return embeddings