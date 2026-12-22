import os
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_chunks(file, size=120, overlap=30):
    """Read a PDF and split each page into overlapping word chunks."""
    chunks = []
    for number, page in enumerate(PdfReader(file).pages, 1):
        words = (page.extract_text() or "").split()
        for i in range(0, len(words), size - overlap):
            chunks.append({"page": number, "text": " ".join(words[i:i + size])})
    return chunks


def retrieve(question, chunks, k=3):
    """Return the k chunks most similar to the question."""
    if not chunks:
        return []
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    scores = cosine_similarity(vectorizer.transform([question]), matrix)[0]
    best = scores.argsort()[::-1][:k]
    return [chunks[i] for i in best if scores[i] > 0]


def answer(question, passages):
    """Write an answer with an LLM if a key is set, else return the best passage."""
    if not passages:
        return "Nothing in the document matches that question."
    if not os.getenv("ANTHROPIC_API_KEY"):
        return passages[0]["text"]
    from anthropic import Anthropic
    context = "\n\n".join(f"[page {p['page']}] {p['text']}" for p in passages)
    reply = Anthropic().messages.create(
        model=os.getenv("MODEL", "claude-haiku-5-5"),
        max_tokens=500,
        system="Answer only from the context and cite page numbers. Say if it is not there.",
        messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}],
    )
    return "".join(b.text for b in reply.content if b.type == "text")
