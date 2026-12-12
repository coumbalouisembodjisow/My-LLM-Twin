import base64, time, pymupdf, requests

PROMPT = """Transcris fidèlement cette slide de cours.
- Recopie le texte tel quel, dans sa langue d'origine.
- Écris chaque formule en LaTeX entre $...$ ($$...$$ si elle est isolée).
- Si la slide contient un schéma ou un graphique, ajoute une ligne
  "Schéma :" qui le décrit en une ou deux phrases (axes, courbes, ce qu'il illustre).
- N'invente rien et n'ajoute aucun commentaire."""

def page_to_b64(pdf_path, page_index, zoom=1.5):
    doc = pymupdf.open(pdf_path)
    pix = doc[page_index].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
    return base64.b64encode(pix.tobytes("png")).decode()

def transcribe_page(pdf_path, page_index, model="qwen2.5vl:3b"):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT,
                      "images": [page_to_b64(pdf_path, page_index)]}],
        "stream": False,
        "options": {"num_ctx": 8192, "temperature": 0},
    }
    r = requests.post("http://localhost:11434/api/chat", json=payload, timeout=600)
    if not r.ok:
        print("Erreur Ollama :", r.text)
        r.raise_for_status()
    return r.json()["message"]["content"]

pdf = "data/raw/courses/Machine_Learning/Regression.pdf"
for p in [3, 4, 5, 6]:      # Linear regression, residual, In 2D, Closed form
    t0 = time.time()
    print(f"=== page {p} ({time.time() - t0:.0f}s) ===")
    print(transcribe_page(pdf, p), "\n")