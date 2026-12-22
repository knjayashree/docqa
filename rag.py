import os
from functools import lru_cache

import numpy as np
import ollama
from fastembed import TextEmbedding
from pypdf import PdfReader


@lru_cache
def embedder():
    return TextEmbedding("BAAI/bge-small-en-v1.5")


def load_chunks(file, size=120, overlap=30):
    """Split a PDF into overlapping chunks and embed each one."""
    chunks = []
    for number, page in enumerate(PdfReader(file).pages, 1):
        words = (page.extract_text() or "").split()
        for i in range(0, len(words), size - overlap):
            chunks.append({"page": number, "text": " ".join(words[i:i + size])})
    for chunk, vector in zip(chunks, embedder().embed([c["text"] for c in chunks])):
        chunk["vector"] = vector
    return chunks


def retrieve(question, chunks, k=3):
    """Return the k chunks closest in meaning to the question."""
    if not chunks:
        return []
    query = next(iter(embedder().query_embed(question)))
    matrix = np.array([c["vector"] for c in chunks])
    scores = matrix @ query / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(query))
    return [chunks[i] for i in scores.argsort()[::-1][:k]]


def answer(question, passages):
    """Generate an answer grounded in the retrieved passages."""
    context = "\n\n".join(f"[page {p['page']}] {p['text']}" for p in passages)
    reply = ollama.chat(
        model=os.getenv("MODEL", "llama3.2"),
        messages=[
            {"role": "system", "content": "Answer only from the context and cite page numbers. If it is not there, say so."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return reply["message"]["content"]
