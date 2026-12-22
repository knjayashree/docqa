# DocQA: AI-powered RAG app for PDFs

Upload a PDF and ask questions about it.

1. The text is split into chunks and turned into embeddings (BGE small).
2. The chunks closest in meaning to your question are retrieved.
3. A local LLM (Llama 3.2 via Ollama) answers from those chunks and cites pages.

Built with Python, Flask, FastEmbed and Ollama. No API key needed.

## Run

Install Ollama from https://ollama.com, then:

    ollama pull llama3.2
    pip install -r requirements.txt
    python app.py

Open http://127.0.0.1:5000. The first upload downloads the embedding model.

## Limits
- One user and one document at a time, held in memory
- Scanned PDFs need OCR
