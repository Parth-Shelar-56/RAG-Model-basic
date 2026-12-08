# Gemini RAG Chatbot (Streamlit)

Chat with your PDFs / text / markdown files. The API key and model are set via `.env` only (default model: `gemini-3.5-flash-lite`).
(`gemini-embedding-001`); answers stream from a Gemini model with inline citations.

## Important step before running the project
Add a .env file.
In that .env file add your Gemini API key in a variable "GEMINI_API_KEY"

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

## What I learned
RAG is retrieval first, generation second. Answer quality depends mostly on chunking and retrieval, not the LLM. Chunk size and overlap noticeably change results.
Embeddings need the right task type. Using RETRIEVAL_DOCUMENT for chunks and RETRIEVAL_QUERY for questions improves matching, and truncated embeddings must be normalized before cosine similarity.
Grounding prompts reduce hallucination. Telling the model to answer only from the context, cite sources, and admit when it can't find an answer makes responses more trustworthy.
Follow-up questions break naive retrieval. Adding the previous user turn to the search query helps "what about X?" style questions.
Model names go stale. Hardcoding a model caused a 404 when Google retired it, so the model is now configurable via .env.
Never expose secrets in the UI. API keys belong in environment variables, not in a text box.
Streamlit reruns the whole script on every interaction, so state (chat history, vector store) must live in st.session_state.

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
