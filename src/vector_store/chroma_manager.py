from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import hashlib

from src.embeddings.embedding_model import get_embeddings


def initialize_vector_store(collection_name="courses_e5", distance_metric="cosine"):
    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embeddings(),
        collection_configuration={"hnsw": {"space": distance_metric}},
        persist_directory="./vector_store/chroma_db",
    )

def generate_chunk_id(chunk):
    to_hash=chunk.page_content + " " + chunk.metadata["source"] + " " + str(chunk.metadata["page"])
    return hashlib.sha256(to_hash.encode("utf-8")).hexdigest()
    
    
    

def add_documents_to_store(vector_store,chunks):
    ids=[generate_chunk_id(chunk) for chunk in chunks]
    existing_ids=set(vector_store.get()["ids"])
    ids_to_add=[]
    chunks_to_add=[]
    for chunk, chunk_id in zip(chunks, ids):
        if chunk_id not in existing_ids:
            ids_to_add.append(chunk_id)
            chunks_to_add.append(chunk)
            
    if chunks_to_add:
        vector_store.add_documents(documents=chunks_to_add,ids=ids_to_add)
        print(f"{len(chunks_to_add)} nouveaux chunks ajoutés.")
    else:
        print("Aucun nouveau chunk à ajouter.")
        
    return vector_store
    
    