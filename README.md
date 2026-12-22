# DocQA: ask questions about a PDF

A Flask app that finds the passages in a PDF that match your question (TF-IDF retrieval) and shows them with page numbers. With an API key, an LLM writes the answer from those passages.

## Run

    python -m venv venv
    source venv/bin/activate      # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    python app.py

Open http://127.0.0.1:5000

Optional: set `ANTHROPIC_API_KEY` for written answers (paid API). Never commit the key.

## Limits and next steps
- Single user, one document at a time, held in memory
- Keyword matching only: try embeddings next
- Scanned PDFs need OCR
