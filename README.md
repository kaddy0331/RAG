# Course-Doc RAG QA System

A RAG (Retrieval-Augmented Generation) QA project for course documents, built with **LangChain + Chroma + DashScope (Qwen)** and delivered with **Streamlit** dual apps.

## Features

- Document ingestion app (`app_file_uploader.py`)
- QA chat app (`app_qa.py`)
- Multi-format ingestion: `txt`, `md`, `pdf`, `docx`
- Text chunking and vector indexing with Chroma
- Hybrid retrieval pipeline:
  - BM25 sparse retrieval
  - Dense vector retrieval
  - HyDE query expansion
  - RRF fusion
  - Rerank before generation
- Session-based multi-turn conversation history

## Project Structure

```text
.
├─ app_file_uploader.py      # Streamlit app for document ingestion
├─ app_qa.py                 # Streamlit app for chat QA
├─ rag.py                    # RAG orchestration pipeline
├─ hybrid_retriever.py       # HyDE + Hybrid + Rerank retrieval logic
├─ knowledge_base.py         # Chunking + ingestion service
├─ vector_stores.py          # Chroma wrapper
├─ file_history_store.py     # Local chat history storage
├─ config_data.py            # Configs
└─ data/                     # Sample knowledge files
```

## Quick Start

1. Create and activate a Python virtual environment (recommended Python 3.9+).
2. Install dependencies:

```bash
pip install streamlit langchain langchain-core langchain-community langchain-chroma chromadb pypdf python-docx dashscope
```

3. Configure DashScope API Key in your environment:

```bash
export DASHSCOPE_API_KEY=your_key_here
```

Windows PowerShell:

```powershell
$env:DASHSCOPE_API_KEY="your_key_here"
```

4. Run ingestion app:

```bash
streamlit run app_file_uploader.py
```

5. Run QA app:

```bash
streamlit run app_qa.py
```

## Notes

- Local vector DB persists in `./chroma_db`.
- Local chat history persists in `./chat_history`.
- Upload dedup is tracked in `./md5.text`.

