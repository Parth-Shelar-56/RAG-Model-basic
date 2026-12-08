# Gemini RAG Chatbot (Streamlit)

Chat with your PDFs / text / markdown files. The API key and model are set via `.env` only (default model: `gemini-3.5-flash-lite`).
(`gemini-embedding-001`); answers stream from a Gemini model with inline citations.

## Run
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Outputs

**User Interface (Streamlit)** -
Simple Ui that shows settings related to document data chunnks and an option document upload. 

![Alt text](ui.png)

**File selection and indexing** -
I have selected a document that contain basic concepts of Thermodynamics. 

![Alt text](indexdoc.png)

**Chat with the agent** -

![Alt text](chatout1.png)

![Alt text](chatout2.png)

## How it works
1. **Ingest** – extract text (pypdf), split into overlapping chunks.
2. **Embed** – `RETRIEVAL_DOCUMENT` embeddings, 768-dim, normalized.
3. **Retrieve** – embed the question (`RETRIEVAL_QUERY`), cosine top-k via NumPy.
4. **Generate** – retrieved chunks + recent chat history -> Gemini, streamed to the UI.

## Files
- `app.py` – Streamlit UI
- `rag.py` – chunking, vector store, Gemini embedding/generation

## Notes / next steps
- The vector store is in-memory (resets when the session ends). To persist, swap
  `VectorStore` for Chroma, FAISS, or pgvector — the interface is just `add` / `search`.
- Scanned PDFs need OCR first (no text layer = nothing to index).
