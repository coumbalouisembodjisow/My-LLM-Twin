from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def group_pages(docs, window=3, stride=2):
    """Fusionne 3 slides consécutives (avec 1 slide de recouvrement) + nom du cours."""
    by_source = {}
    for d in docs:
        by_source.setdefault(d.metadata["source"], []).append(d)

    grouped = []
    for source, pages in by_source.items():
        pages.sort(key=lambda d: d.metadata["page"])
        course = Path(source).stem
        for start in range(0, len(pages), stride):
            block = pages[start:start + window]
            text = "\n\n".join(p.page_content for p in block if p.page_content.strip())
            if not text.strip():
                continue
            meta = dict(block[0].metadata)
            meta["page_end"] = block[-1].metadata["page"]
            grouped.append(Document(page_content=f"Course: {course}\n\n{text}", metadata=meta))
    return grouped

def text_chunker(cleaned_docs):
    grouped = group_pages(cleaned_docs)          # sans le préfixe "Course: ..." dans group_pages
    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=100)
    chunks = splitter.split_documents(grouped)
    for c in chunks:
        course = Path(c.metadata["source"]).stem
        c.page_content = f"Course: {course}\n\n{c.page_content}"
    return chunks