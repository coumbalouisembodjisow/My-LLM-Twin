
from src.vector_store.chroma_manager import initialize_vector_store
from src.retrieval.eval_retrieval import evaluate_retrieval, eval_set, diagnose
from src.ingestion.multi_pdf_ingestion import multi_pdf_ingestion

courses_dir = r"C:\Users\lenovo\My-LLM-Twin\data\raw\courses"

vector_store = multi_pdf_ingestion(
    courses_dir=courses_dir,
    collection_name="courses_e5",
    distance_metric="cosine"
)

print("Nombre de chunks :", vector_store._collection.count())

evaluate_retrieval(vector_store, eval_set, k=5)
diagnose(vector_store, eval_set, k=5)